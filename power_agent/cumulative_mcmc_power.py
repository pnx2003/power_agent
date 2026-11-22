"""Turn-level cumulative power MCMC with a frozen task-root and action replay.

The target is the product of model action probabilities raised to alpha,
conditional on reproducible environment transitions. Replay differences are
diagnostic only, so this is approximate when environment transitions differ.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import shlex
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from harbor.agents.terminus_2.terminus_2 import Terminus2
from research.agents.public_prefix_branch_smc_20260830 import (
    _charge_response_usage,
    _clone_chat,
)

from power_agent.incremental_mcmc_power_smc import (
    ActionTurn,
    IncrementalMCMCPowerSMC,
    MCMCState,
)


@dataclass
class RecordedActionTurn(ActionTurn):
    sample_id: int = 0
    input_prompt: str = ""
    seed: int = 0
    terminal_output: str = ""
    timeout_occurred: bool = False


def suffix_log_acceptance(current: MCMCState, proposed: MCMCState, alpha: float) -> float:
    """Uniform turn cuts, full suffix scores, and a fixed stage horizon."""
    return (
        alpha * (proposed.cumulative_base_score - current.cumulative_base_score)
        + current.cumulative_proposal_score - proposed.cumulative_proposal_score
        + math.log(len(current.turns)) - math.log(len(proposed.turns))
    )


class CumulativeMCMCPower(IncrementalMCMCPowerSMC):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self._score_mode != "strict_full_score":
            raise ValueError("Cumulative power MCMC requires summed token logprobs")
        if not math.isfinite(self._fixed_alpha) or self._fixed_alpha < 1:
            raise ValueError("fixed_alpha must be finite and >= 1")
        # Context fitting belongs to the fixed proposal policy, not a separate
        # summarizer invoked only while publishing the selected trajectory.
        self._enable_summarize = False

    @staticmethod
    def name() -> str:
        return "cumulative-mcmc-power"

    def version(self) -> str:
        return "2026.09.05.6"

    async def run(self, instruction, environment, context):
        try:
            await super().run(instruction, environment, context)
        finally:
            metadata = dict(context.metadata or {})
            details = metadata.pop("incremental_mcmc_power_smc", {})
            details.update(
                sampling_unit="agent_turn",
                cut_scope="entire_accumulated_trajectory",
                restore_method="root_snapshot_and_action_replay_diagnostic_only",
                replay_mismatch_policy="log_only",
                final_environment="promoted_selected_live_branch",
                target="model_action_probability_power_conditional_on_reproducible_environment",
            )
            metadata["cumulative_mcmc_power"] = details
            context.metadata = metadata

    def _seed(self, stage: int, iteration: int) -> int:
        return (self._sampling_seed + stage * 1000003 + iteration * 1009) % (2**31 - 1)

    def _event(self, event: str, **values: Any) -> None:
        with (self.logs_dir / "cumulative_mcmc_events.jsonl").open("a") as stream:
            stream.write(json.dumps({
                "event": event, "stage": self._stage,
                "timestamp": datetime.now(UTC).isoformat(),
                **values,
            }) + "\n")

    async def _propose_next_turn(self, chat, prompt, seed):
        turn = RecordedActionTurn(**vars(await super()._propose_next_turn(chat, prompt, seed)))
        self._sample_serial += 1
        turn.sample_id = self._sample_serial
        turn.input_prompt = prompt
        turn.seed = seed
        return turn

    def _turn_scores(self, response):
        result = super()._turn_scores(response)
        if len(result[2]) != len(response.completion_token_ids or []):
            raise RuntimeError("token scores do not cover the full sampled response")
        if not all(math.isfinite(value) for value in result[2] + result[3]):
            raise RuntimeError("nonfinite token logprob in power MCMC")
        return result

    async def _execute_turn_commands(self, commands, session):
        return await Terminus2._execute_commands(self, commands, session)

    async def _advance_turn_in_branch(
        self, turn, session, pending_completion, *, record_transition=True,
        execution_result=None,
    ):
        timeout, output = False, ""
        if not (turn.feedback and "ERROR:" in turn.feedback):
            if execution_result is None:
                timeout, output = await self._execute_turn_commands(turn.commands, session)
                self._speculative_environment_calls += len(turn.commands)
            else:
                timeout, output = execution_result
        observation, pending, terminal = self._transition_after_turn(
            turn, output, pending_completion
        )
        if record_transition:
            turn.observation = observation
            turn.pending_completion_after = pending
            turn.terminal = terminal
            turn.terminal_output = output
            turn.timeout_occurred = timeout
            self._event(
                "sample", sample_id=turn.sample_id, seed=turn.seed,
                branch=session.environment.session_id,
                input_prompt=turn.input_prompt, response=turn.response.content,
                reasoning_content=turn.response.reasoning_content,
                completion_token_ids=turn.response.completion_token_ids,
                base_logprobs=turn.base_logprobs,
                proposal_logprobs=turn.proposal_logprobs,
                observation=observation, terminal_output=output,
                pending_completion_before=pending_completion,
                pending_completion_after=pending, terminal=terminal,
                timeout_occurred=timeout,
                context_budget=(turn.response.extra or {}).get("context_budget"),
            )
        return observation, pending, terminal

    async def _restore_prefix(self, turns, root_chat, root_prompt, session):
        chat = _clone_chat(root_chat)
        prompt, pending = root_prompt, False
        mismatches = 0
        for step, turn in enumerate(turns):
            self._commit_planned_response(chat, prompt, turn.response)
            observation, restored_pending, terminal = await self._advance_turn_in_branch(
                turn, session, pending, record_transition=False
            )
            matches = (
                self._prompts_equivalent(turn.observation, observation)
                and restored_pending == turn.pending_completion_after
                and terminal == turn.terminal
            )
            self._event(
                "restore_step", agent_step=step, sample_id=turn.sample_id,
                branch=session.environment.session_id, matches=matches,
                pending_completion_before=pending,
                pending_completion_after=restored_pending,
                expected_observation=turn.observation, actual_observation=observation,
                terminal=terminal,
            )
            if not matches:
                mismatches += 1
            # Keep retained-prefix scores conditioned on their original context.
            prompt, pending = turn.observation, turn.pending_completion_after
        self._event(
            "restore_complete", cut_point=len(turns),
            context_sample_ids=[turn.sample_id for turn in turns],
            next_prompt=prompt, pending_completion=pending,
            message_count=len(chat.messages),
            branch=session.environment.session_id,
            replay_mismatch_steps=mismatches,
        )
        return chat, prompt, pending, mismatches

    async def _reset_branch(self, branch_set, index, hostname):
        environment = self._environment
        branch = shlex.quote(branch_set.branch_containers[index])
        removed = await environment._vm_exec(f"sudo docker rm -f {branch}", timeout_sec=120)
        if removed.return_code:
            raise RuntimeError(f"could not reset MCMC branch {index}: {removed.stderr}")
        started = await environment._vm_exec(
            f"sudo docker run -d --name {branch} --hostname {shlex.quote(hostname)} "
            f"--network {shlex.quote(branch_set.network_mode)} -it --restart no "
            f"{shlex.quote(branch_set.snapshot_image)}", timeout_sec=120,
        )
        if started.return_code:
            raise RuntimeError(f"could not restart MCMC branch {index}: {started.stderr}")
        cwd = branch_set.canonical_shell_state.cwd
        return await self._make_branch_session(branch_set, index, cwd)

    async def _make_branch_session(self, branch_set, index, cwd):
        session = await super()._make_branch_session(branch_set, index, cwd)
        # Docker injects runtime files into / on every run. Restore the root
        # mtime from the snapshot so ls -l of a task's parent is reproducible.
        result = await session.environment.exec(
            f"touch -m -d {shlex.quote(self._root_mtime)} -- /",
            user="root", timeout_sec=30,
        )
        if result.return_code:
            raise RuntimeError(f"could not restore root directory mtime: {result.stderr}")
        return session

    def _state(self, turns):
        return MCMCState(turns, *self._compute_state_score(turns))

    def _context_for_state(self, root_chat, root_prompt, turns):
        chat = _clone_chat(root_chat)
        prompt, pending = root_prompt, False
        for turn in turns:
            self._commit_planned_response(chat, prompt, turn.response)
            prompt, pending = turn.observation, turn.pending_completion_after
        return chat, prompt, pending

    async def _sample_cumulative(self, root_prompt, chat):
        environment = self._environment
        root_chat = _clone_chat(chat)
        hostname = await environment._inspect_branch_parent_hostname(environment._container_name)
        root_stat = await environment.exec("stat -c %y /", user="root", timeout_sec=30)
        if root_stat.return_code:
            raise RuntimeError(f"could not capture root directory mtime: {root_stat.stderr}")
        self._root_mtime = root_stat.stdout.strip()
        branches = await environment.create_branch_set(2, idle_tmux_session=self.name())
        responses = []
        self._event(
            "root_snapshot", snapshot=branches.token,
            restore_method="root_filesystem_snapshot_and_action_replay_diagnostic_only",
            replay_mismatch_policy="log_only",
            root_prompt=root_prompt, initial_messages=root_chat.messages,
            root_directory_mtime=self._root_mtime,
            model=self._model_name, sampling_seed=self._sampling_seed,
            alpha=self._fixed_alpha, proposal_temperature=self._proposal_temperature,
            block_size=self._block_size, mcmc_steps=self._mcmc_steps,
            max_turns=self._max_episodes,
        )
        try:
            selected_index = 0
            selected_session = await self._make_branch_session(
                branches, selected_index, branches.canonical_shell_state.cwd
            )
            current = self._state([])
            for horizon in range(self._block_size, self._max_episodes + self._block_size, self._block_size):
                stage_started = time.monotonic()
                horizon = min(horizon, self._max_episodes)
                self._stage += 1
                extension_chat, prompt, pending = self._context_for_state(
                    root_chat, root_prompt, current.turns
                )
                extension = await self._sample_branch_suffix(
                    extension_chat, prompt, self._seed(self._stage, 0),
                    horizon - len(current.turns), selected_session, pending, responses,
                )
                current = self._state(current.turns + extension)
                accepts = mismatches = 0
                for iteration in range(self._mcmc_steps):
                    cut = self._rng.randrange(len(current.turns))
                    await environment._pause_branch_parent(branches.branch_containers[selected_index])
                    proposal_index = 1 - selected_index
                    proposal_session = await self._reset_branch(branches, proposal_index, hostname)
                    proposal_chat, prompt, pending, replay_mismatches = await self._restore_prefix(
                        current.turns[:cut], root_chat, root_prompt, proposal_session
                    )
                    mismatches += int(replay_mismatches > 0)
                    suffix = await self._sample_branch_suffix(
                        proposal_chat, prompt, self._seed(self._stage, iteration + 1),
                        horizon - cut, proposal_session, pending, responses,
                    )
                    proposed = self._state(current.turns[:cut] + suffix)
                    log_ratio = suffix_log_acceptance(current, proposed, self._fixed_alpha)
                    log_uniform = math.log(max(self._rng.random(), 1e-300))
                    accepted = log_uniform < min(0.0, log_ratio)
                    self._event(
                        "proposal", iteration=iteration, cut_point=cut, horizon=horizon,
                        current_length=len(current.turns), proposed_length=len(proposed.turns),
                        current_base=current.cumulative_base_score,
                        proposed_base=proposed.cumulative_base_score,
                        current_proposal=current.cumulative_proposal_score,
                        proposed_proposal=proposed.cumulative_proposal_score,
                        log_acceptance_ratio=log_ratio, log_uniform=log_uniform,
                        accepted=accepted, proposed_sample_ids=[t.sample_id for t in proposed.turns],
                        replay_mismatch_steps=replay_mismatches,
                    )
                    if accepted:
                        current, selected_index, selected_session = proposed, proposal_index, proposal_session
                        accepts += 1
                    else:
                        await environment._unpause_branch_parent(branches.branch_containers[selected_index])
                row = {
                    "stage": self._stage, "horizon": horizon, "total_turns": len(current.turns),
                    "cut_start": 0, "terminal": current.turns[-1].terminal,
                    "accepts": accepts, "acceptance_rate": accepts / self._mcmc_steps,
                    "branch_replay_mismatches": mismatches,
                    "selected_sample_ids": [t.sample_id for t in current.turns],
                    "base_score": current.cumulative_base_score,
                    "proposal_score": current.cumulative_proposal_score,
                    "log_target_over_proposal": current.log_weight(self._fixed_alpha),
                    "speculative_environment_calls": self._speculative_environment_calls,
                    "model_calls": len(responses),
                    "stage_wall_seconds": time.monotonic() - stage_started,
                }
                self._diagnostics.append(row)
                self._event("stage_selected", **row)
                if current.turns[-1].terminal:
                    break
            await environment.promote_branch(branches, selected_index)
            self._event("environment_promoted", branch_index=selected_index,
                        selected_sample_ids=[t.sample_id for t in current.turns])
            return current
        finally:
            _charge_response_usage(chat, responses)
            if environment._active_branch_set == branches:
                await asyncio.shield(environment.discard_branch_set(branches))

    async def _run_agent_loop(self, initial_prompt, chat, original_instruction=""):
        self._sample_serial = 0
        self._rng = random.Random(self._sampling_seed)
        self._publishing = False
        self._selected_state = await self._sample_cumulative(initial_prompt, chat)
        self._publish_index = 0
        self._publishing = True
        try:
            await super()._run_agent_loop(initial_prompt, chat, original_instruction)
        finally:
            self._publishing = False

    async def _handle_llm_interaction(self, chat, prompt, original_instruction="", session=None):
        turn = self._selected_state.turns[self._publish_index]
        if not self._prompts_equivalent(turn.input_prompt, prompt):
            raise RuntimeError("selected trajectory publication changed the policy context")
        self._publish_index += 1
        self._turn_count = self._publish_index
        self._published_turn = turn
        self._commit_planned_response(chat, prompt, turn.response)
        return turn.commands, turn.complete, turn.feedback, turn.analysis, turn.plan, turn.response

    async def _execute_commands(self, commands, session):
        if self._publishing:
            turn = self._published_turn
            return turn.timeout_occurred, turn.terminal_output
        return await super()._execute_commands(commands, session)
