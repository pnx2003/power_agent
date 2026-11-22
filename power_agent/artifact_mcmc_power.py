"""Cumulative agent-turn MH using saved filesystem results, without replay.

Checkpoints contain files and cwd, not process memory, shell-local variables,
or live connections. Agent messages and observations come from retained turns.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import shlex
import time
from dataclasses import dataclass, replace
from pathlib import PurePosixPath

import httpx
from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo
from pnx.agentbay_env import AgentBayTransportError
from research.agents.public_prefix_branch_smc_20260830 import (
    AgentBayBranchEnvironmentView,
    _charge_response_usage,
    _clone_chat,
)

from power_agent.artifact_session import ArtifactTmuxSession
from power_agent.candidate_identity import candidate_fingerprint
from power_agent.cumulative_mcmc_power import CumulativeMCMCPower, suffix_log_acceptance
from power_agent.incremental_mcmc_power_smc import IncompleteGenerationError
from power_agent.power_kernel import (
    cut_log_correction,
    cut_probabilities,
    token_mass_cut_probabilities,
    turn_tilt_weight,
)
from power_agent.power_repetition import (
    REPETITION_POLICY_V2 as REPETITION_POLICY,
)
from power_agent.power_repetition import (
    RepetitionStep,
    repetition_adjustment,
)
from power_agent.power_repetition import (
    repetition_matches_v2 as repetition_matches,
)
from power_agent.power_selection import candidate_evidence, select_candidate

PROCESS_SCAN_AWK = r'''
BEGIN {
    for (i = 1; i < ARGC; i++) {
        name = state = pid = parent = ""
        while ((getline line < ARGV[i]) > 0) {
            split(line, fields)
            if (fields[1] == "Name:") name = fields[2]
            if (fields[1] == "State:") state = fields[2]
            if (fields[1] == "Pid:") pid = fields[2]
            if (fields[1] == "PPid:") parent = fields[2]
        }
        close(ARGV[i])
        if (pid != "" && parent != "" && state != "" && name != "")
            print pid, parent, state, name
    }
    exit
}
'''


@dataclass(frozen=True)
class ArtifactCheckpoint:
    image: str | None
    cwd: str
    sample_id: int
    tmux_prefix_pending: bool = False


class SamplingBudgetExhausted(TimeoutError):
    """Stop at a boundary while leaving time to publish the incumbent."""


class InvalidActionGenerationError(IncompleteGenerationError):
    """Repeated generations completed but did not contain a valid agent action."""


class UnrestorableTurnError(RuntimeError):
    """A turn could not reach a state covered by the checkpoint backend."""


def checkpoint_log_acceptance(current, proposed, alpha, current_cut_count, proposed_cut_count,
                              *, repetition_penalty=0.0, current_repetitions=0,
                              proposed_repetitions=0):
    return (suffix_log_acceptance(current, proposed, alpha)
            - math.log(len(current.turns) / len(proposed.turns))
            + math.log(current_cut_count / proposed_cut_count)
            + repetition_adjustment(repetition_penalty, current_repetitions,
                                     proposed_repetitions))


def length_normalized_log_acceptance(
        current, proposed, alpha, current_cut_count, proposed_cut_count,
        current_token_count, proposed_token_count, *, reference_tokens,
        current_base_score=None, current_proposal_score=None,
        proposed_base_score=None, proposed_proposal_score=None):
    """Legacy fixed-scale geometric-mean heuristic for old token-block configs.

    This is not equivalent to a sequence-power MH ratio: normalizing the
    proposal log probability changes the target. The v27 Agent-step mode uses
    the explicitly defined base-policy tilt in ``turn_tilt_weight`` instead.
    """
    if current_token_count <= 0 or proposed_token_count <= 0:
        raise ValueError("length-normalized scores require non-empty suffixes")
    current_base_score = (current.cumulative_base_score
                          if current_base_score is None else current_base_score)
    current_proposal_score = (current.cumulative_proposal_score
                              if current_proposal_score is None else current_proposal_score)
    proposed_base_score = (proposed.cumulative_base_score
                           if proposed_base_score is None else proposed_base_score)
    proposed_proposal_score = (proposed.cumulative_proposal_score
                               if proposed_proposal_score is None else proposed_proposal_score)
    current_weight = reference_tokens * (
        alpha * current_base_score / current_token_count
        - current_proposal_score / current_token_count
    )
    proposed_weight = reference_tokens * (
        alpha * proposed_base_score / proposed_token_count
        - proposed_proposal_score / proposed_token_count
    )
    return (proposed_weight - current_weight
            + math.log(current_cut_count) - math.log(proposed_cut_count))


class RecordedPublicationSession:
    """A recorded trajectory is publishable independently of the live terminal.

    Terminus2 only needs this liveness method during record publication;
    _execute_commands already returns the stored turn output in that phase.
    This object deliberately holds no environment or remote-session reference.
    """

    async def is_session_alive(self):
        return True


class ArtifactMCMCPower(CumulativeMCMCPower):
    _repetition_penalty = 0.0

    def __init__(self, *args, sampling_budget_sec=13800,
                 sampling_boundary_reserve_sec=120, defer_mcmc_while_busy=True,
                 max_turns=None, repetition_penalty=0.0, block_num=None,
                 length_normalize_scores=False, token_block_mode=True,
                 trajectory_score_mode='token_sum', recent_cut_probability=0.9,
                 recent_cut_limit=4, cut_distribution_mode='boundary_mixture',
                 completed_candidate_limit=8,
                 final_candidate_selection=True, selector_timeout_sec=90,
                 proposal_timeout_sec=600, proposal_budget_fraction=0.4,
                 incumbent_generation_attempts=6, preserve_live_on_action_error=True,
                 require_restorable_turns=False, restorable_poll_interval_sec=5,
                 restorable_turn_timeout_sec=None,
                 **kwargs):
        # Match Terminus2's effectively time-limited default, not B * M.
        super().__init__(*args, max_turns=1000000 if max_turns is None else max_turns, **kwargs)
        self._sampling_budget_sec = (
            None if sampling_budget_sec is None else float(sampling_budget_sec)
        )
        if self._sampling_budget_sec is not None and self._sampling_budget_sec <= 0:
            raise ValueError('sampling_budget_sec must be positive')
        self._sampling_boundary_reserve_sec = float(sampling_boundary_reserve_sec)
        if (self._sampling_budget_sec is None
                and self._sampling_boundary_reserve_sec != 0):
            raise ValueError(
                'sampling_boundary_reserve_sec must be zero without a sampling budget')
        if (self._sampling_budget_sec is not None
                and not 0 <= self._sampling_boundary_reserve_sec < self._sampling_budget_sec):
            raise ValueError('sampling_boundary_reserve_sec must be in [0, sampling_budget_sec)')
        self._defer_mcmc_while_busy = bool(defer_mcmc_while_busy)
        self._token_block_mode = bool(token_block_mode)
        self._trajectory_score_mode = str(trajectory_score_mode)
        self._block_num = int(block_num) if block_num is not None else None
        if self._block_num is not None and self._block_num <= 0:
            raise ValueError('block_num must be positive')
        self._repetition_penalty = float(repetition_penalty)
        self._length_normalize_scores = bool(length_normalize_scores)
        self._recent_cut_probability = float(recent_cut_probability)
        self._recent_cut_limit = int(recent_cut_limit)
        self._cut_distribution_mode = str(cut_distribution_mode)
        if self._cut_distribution_mode not in {
                'boundary_mixture', 'policy_token_mass', 'exact_policy_token'}:
            raise ValueError(
                'cut_distribution_mode must be boundary_mixture, '
                'policy_token_mass, or exact_policy_token')
        cut_probabilities([0], self._recent_cut_probability, self._recent_cut_limit)
        self._completed_candidate_limit = int(completed_candidate_limit)
        self._final_candidate_selection = bool(final_candidate_selection)
        self._selector_timeout_sec = float(selector_timeout_sec)
        self._proposal_timeout_sec = (
            None if proposal_timeout_sec is None else float(proposal_timeout_sec)
        )
        self._proposal_budget_fraction = (
            None if proposal_budget_fraction is None else float(proposal_budget_fraction)
        )
        self._incumbent_generation_attempts = int(incumbent_generation_attempts)
        self._preserve_live_on_action_error = bool(preserve_live_on_action_error)
        self._require_restorable_turns = bool(require_restorable_turns)
        self._restorable_poll_interval_sec = float(restorable_poll_interval_sec)
        self._restorable_turn_timeout_sec = (
            None if restorable_turn_timeout_sec is None
            else float(restorable_turn_timeout_sec)
        )
        if self._require_restorable_turns:
            self._preserve_live_on_action_error = False
        if (self._completed_candidate_limit < 1 or self._selector_timeout_sec <= 0
                or (self._proposal_timeout_sec is not None
                    and self._proposal_timeout_sec <= 0)
                or (self._proposal_budget_fraction is not None
                    and not 0 < self._proposal_budget_fraction <= 1)
                or (self._sampling_budget_sec is None
                    and self._proposal_budget_fraction is not None)
                or self._incumbent_generation_attempts < 1
                or self._restorable_poll_interval_sec <= 0
                or (self._restorable_turn_timeout_sec is not None
                    and self._restorable_turn_timeout_sec <= 0)):
            raise ValueError('Invalid candidate, recovery, or proposal budget configuration')
        repetition_adjustment(self._repetition_penalty, 0, 0)

    def version(self):
        return '2026.09.20.2'

    def _get_completion_confirmation_message(self, terminal_output):
        return (super()._get_completion_confirmation_message(terminal_output)
                + '\nBefore confirming completion, compare your deliverables against the original '
                'task requirements. Use the next action to check any file, behavior, or performance '
                'claim that is not already supported by tool output. Prefer a small relevant '
                'check over repeating installation or rewriting completed work. If a check fails, '
                'continue fixing the task. A statement that the task is complete is not evidence. '
                'For running services, test a fresh client connection and then close temporary '
                'diagnostic clients, leaving the service running and available to another client. '
                'If trapped in a raw console, C-b followed by c opens a new host-shell window '
                'in this same container; it does not stop existing processes.')

    def _repetitions(self, turns, checkpoints):
        return repetition_matches([
            RepetitionStep(
                sample_id=turn.sample_id,
                commands=tuple(command.keystrokes for command in turn.commands),
                output=turn.terminal_output,
                cwd_before=checkpoints[index].cwd,
                cwd_after=checkpoints[index + 1].cwd,
                idle_before=checkpoints[index].image is not None,
                idle_after=checkpoints[index + 1].image is not None,
                timed_out=turn.timeout_occurred,
                complete=turn.complete or turn.terminal,
            ) for index, turn in enumerate(turns)
        ])

    @staticmethod
    def _suffix_scores(turns, cut):
        suffix = turns[cut:]
        base = math.fsum(score for turn in suffix for score in turn.base_logprobs)
        proposal = math.fsum(score for turn in suffix for score in turn.proposal_logprobs)
        tokens = sum(len(turn.response.completion_token_ids or []) for turn in suffix)
        return base, proposal, tokens

    def _step_suffix_weight(self, turns, cut):
        return turn_tilt_weight(turns[cut:], self._fixed_alpha)

    def _sampling_target(self):
        target = 'model_action_probability_power_conditional_on_reproducible_environment'
        if not getattr(self, '_token_block_mode', False) and getattr(
                self, '_trajectory_score_mode', 'token_sum') == 'turn_mean':
            target = 'base_policy_times_exp_alpha_minus_one_turn_mean_logp'
        if getattr(self, '_length_normalize_scores', False):
            target += '_with_fixed_block_geomean_score'
        return target + ('_with_visible_repeat_penalty' if self._repetition_penalty else '')

    async def run(self, instruction, environment, context):
        try:
            await super().run(instruction, environment, context)
        finally:
            details = (context.metadata or {}).get('cumulative_mcmc_power', {})
            details.update(
                restore_method='per_turn_filesystem_checkpoint',
                replay_mismatch_policy='no_replay_or_observation_gate',
                checkpoint_scope='files_and_cwd_plus_recorded_agent_context',
                process_memory_restored=False,
                require_restorable_turns=getattr(
                    self, '_require_restorable_turns', False),
                restorable_turn_timeout_sec=getattr(
                    self, '_restorable_turn_timeout_sec', None),
                unrestorable_turn_policy=(
                    'wait_for_quiescence_then_fail_closed'
                    if getattr(self, '_require_restorable_turns', False)
                    else 'retain_live_state'),
                sampler_stop_reason=getattr(self, '_stop_reason', 'not_started'),
                sampling_budget_sec=self._sampling_budget_sec,
                sampling_boundary_reserve_sec=self._sampling_boundary_reserve_sec,
                block_num=self._block_num,
                defer_mcmc_while_busy=self._defer_mcmc_while_busy,
                target=self._sampling_target(),
                length_normalize_scores=self._length_normalize_scores,
                cut_distribution_mode=getattr(
                    self, '_cut_distribution_mode', 'boundary_mixture'),
                score_reference_tokens=self._block_size,
                repetition_penalty=self._repetition_penalty,
                repetition_policy=REPETITION_POLICY,
                incomplete_generation_policy='discard_attempt_retry_same_prefix',
                invalid_action_policy='discard_attempt_retry_same_prefix',
                sampler_error=getattr(self, '_sampling_error', None),
                recovered_execution_errors=getattr(self, '_execution_errors', []),
                completed_candidate_count=getattr(self, '_completed_candidate_count', 0),
                unique_completed_candidate_count=getattr(
                    self, '_completed_candidate_unique_count', 0),
                final_candidate_selection=getattr(self, '_final_selection', None),
                proposal_wall_seconds=getattr(self, '_proposal_spent_sec', 0),
                proposal_timeout_sec=self._proposal_timeout_sec,
                proposal_budget_fraction=self._proposal_budget_fraction,
                proposal_budget_policy=(
                    'global_sampler_deadline_only'
                    if self._proposal_budget_fraction is None
                    else 'fraction_of_sampling_budget'
                ),
                cut_policy=(
                    'policy_token_mass_bucketed_to_restorable_boundary'
                    if getattr(self, '_cut_distribution_mode', 'boundary_mixture')
                    == 'policy_token_mass'
                    else 'full_support_recent_mixture'),
                recent_cut_probability=self._recent_cut_probability,
                recent_cut_limit=self._recent_cut_limit,
                retained_state_published=getattr(self, '_retained_state_published', False),
                interrupted_result_policy=(
                    'fail_trial_on_unrestorable_turn_otherwise_score_published_retained_state'),
            )

    def _require_sampling_budget(self, boundary):
        if self._sampling_deadline is not None and time.monotonic() >= self._sampling_deadline:
            self._event('sampling_budget_boundary', boundary=boundary)
            raise SamplingBudgetExhausted(boundary)

    def _proposal_budget_sec(self):
        """Return the optional proposal-only cap; the sampler deadline always applies."""
        if self._proposal_budget_fraction is None or self._sampling_budget_sec is None:
            return None
        return self._sampling_budget_sec * self._proposal_budget_fraction

    def _proposal_allowance_sec(self):
        limits = []
        if self._proposal_timeout_sec is not None:
            limits.append(self._proposal_timeout_sec)
        if self._sampling_deadline is not None:
            limits.append(self._sampling_deadline - time.monotonic())
        proposal_budget = self._proposal_budget_sec()
        if proposal_budget is not None:
            limits.append(proposal_budget - self._proposal_spent_sec)
        if not limits:
            return None
        return max(0.001, min(limits))

    async def _run_with_sampling_budget(self, awaitable, boundary):
        """Bound one model/tool operation by the sampler deadline.

        Checking the deadline only before an operation is insufficient: a
        single long LLM request or terminal poll can run into Harbor's outer
        four-hour timeout and cancel the agent before it can publish its
        retained state.  The reserve is meaningful only when every operation
        observes the same deadline.
        """
        try:
            self._require_sampling_budget(boundary)
        except BaseException:
            close = getattr(awaitable, 'close', None)
            if close is not None:
                close()
            raise
        if self._sampling_deadline is None:
            return await awaitable
        remaining = self._sampling_deadline - time.monotonic()
        async with asyncio.timeout(max(0.001, remaining)):
            return await awaitable

    async def _command(self, command, timeout=120):
        result = await self._environment._vm_exec(command, timeout_sec=timeout)
        if result.return_code:
            raise RuntimeError(f'Artifact checkpoint operation failed: {result.stdout} {result.stderr}')
        return result.stdout.strip()

    async def _cwd(self, environment):
        result = await environment.exec(
            f'tmux display-message -p -t {shlex.quote(self.name())} ' + shlex.quote('#{pane_current_path}'),
            user=self._environment.default_user, timeout_sec=30,
        )
        if result.return_code or not result.stdout.strip():
            raise RuntimeError(f'Could not capture checkpoint cwd: {result.stdout} {result.stderr}')
        return result.stdout.strip()

    async def _open_session(self, branches, index, cwd):
        view = AgentBayBranchEnvironmentView(self._environment, branches, index)
        # A committed tmux socket has no corresponding server in a new container.
        await view.exec('rm -rf /tmp/tmux-*', user='root', timeout_sec=30)
        session = ArtifactTmuxSession(
            session_name=self.name(), environment=view,
            logging_path=PurePosixPath(f'/logs/agent/artifact-mcmc-{index}.pane'),
            local_asciinema_recording_path=None, remote_asciinema_recording_path=None,
            pane_width=self._tmux_pane_width, pane_height=self._tmux_pane_height,
            extra_env=self._extra_env, user=self._environment.default_user,
            cwd=cwd, on_recovery=lambda **details: self._event('terminal_recovered', **details),
        )
        await session.start()
        await self._initialize_shell_environment(session)
        await session.send_keys([f'cd -- {shlex.quote(cwd)}', 'Enter'], min_timeout_sec=0.5)
        await session.get_incremental_output()
        session._artifact_baseline_pids = {
            int(row[0]) for row in await self._process_rows(session)
        }
        return session

    async def _process_rows(self, session):
        # getline handles files missing at open, but some awk versions abort
        # on ESRCH when a process exits during the read. Discard that partial
        # inventory and retry: partial output must never prove quiescence.
        for attempt in range(3):
            result = await session.environment.exec(
                'printf \'%s\\n\' "$$"\nexec awk ' + shlex.quote(PROCESS_SCAN_AWK)
                + ' /proc/[0-9]*/status', timeout_sec=30)
            if not result.return_code:
                break
            transient = any(message in (result.stderr or '') for message in (
                'No such process', 'No such file or directory'))
            if not transient or attempt == 2:
                raise RuntimeError(
                    f'Could not inspect pane processes: {result.stdout} {result.stderr}')
            self._event('process_inventory_retry', attempt=attempt + 1,
                        reason='process_exited_during_scan')
            await asyncio.sleep(0.05)
        observer, _, listing = result.stdout.partition('\n')
        session._artifact_observer_pid = int(observer)
        return [line.split(maxsplit=3) for line in listing.splitlines() if line.strip()]

    async def _pane_work(self, session):
        result = await session.environment.exec(
            f'tmux display-message -p -t {shlex.quote(self.name())} '
            + shlex.quote('#{pane_pid}'), timeout_sec=30,
        )
        if result.return_code:
            raise RuntimeError(f'Could not inspect pane: {result.stdout} {result.stderr}')
        pane = int(result.stdout.strip())
        rows = await self._process_rows(session)
        parents = {int(pid): int(parent) for pid, parent, _, _ in rows}
        observers = {session._artifact_observer_pid}
        for observer in list(observers):
            while observer > 1 and observer in parents:
                observer = parents[observer]
                observers.add(observer)
        descendants = {pane}
        while True:
            children = {int(pid) for pid, parent, _, _ in rows if int(parent) in descendants}
            if children <= descendants:
                break
            descendants.update(children)
        baseline = getattr(session, '_artifact_baseline_pids', set(parents))
        return [{'pid': int(pid), 'command': command, 'state': state}
                for pid, _, state, command in rows
                if int(pid) != pane and int(pid) not in observers and not state.startswith('Z')
                and (int(pid) in descendants or int(pid) not in baseline)]

    @staticmethod
    def _cut_points(turns, checkpoints):
        return [i for i in range(len(turns)) if checkpoints[i].image is not None]

    @staticmethod
    def _proposal_cut_points(turns, checkpoints, recent_limit=4):
        """All restorable boundaries have support, including on the reverse move."""
        return ArtifactMCMCPower._cut_points(turns, checkpoints)

    def _cut_distribution(self, cuts, turns=None):
        if getattr(self, '_cut_distribution_mode', 'boundary_mixture') == 'policy_token_mass':
            if turns is None:
                raise ValueError('policy_token_mass cuts require turns')
            return token_mass_cut_probabilities(turns, cuts)
        return cut_probabilities(cuts, getattr(self, '_recent_cut_probability', 0.9),
                                 getattr(self, '_recent_cut_limit', 4))

    def _choose_cut(self, cuts, turns=None):
        if getattr(self, '_cut_distribution_mode', 'boundary_mixture') == 'policy_token_mass':
            distribution = self._cut_distribution(cuts, turns)
            threshold = self._rng.random()
            cumulative = 0.0
            for cut in cuts:
                cumulative += distribution[cut]
                if threshold < cumulative:
                    return cut
            return cuts[-1]
        limit = getattr(self, '_recent_cut_limit', 4)
        if len(cuts) > limit and self._rng.random() < getattr(self, '_recent_cut_probability', 0.9):
            cuts = cuts[-limit:]
        return cuts[self._rng.randrange(len(cuts))]

    @staticmethod
    def _token_count(turns):
        """Number of sampled completion tokens in a retained prefix."""
        return sum(len(turn.response.completion_token_ids or []) for turn in turns)

    async def _execute_turn_commands(self, commands, session):
        timeout, output = await super()._execute_turn_commands(commands, session)
        captured_after_wait = False
        try:
            self._turn_work = await self._pane_work(session)
            if self._turn_work and getattr(self, '_require_restorable_turns', False):
                self._turn_work = await self._wait_for_restorable_turn(
                    session, self._turn_work)
                output = self._limit_output_length(
                    output + '\n' + await session.get_incremental_output())
                timeout = False
                captured_after_wait = True
            if not self._turn_work and not timeout and not captured_after_wait:
                # Capture after the completion check so a completed checkpoint
                # does not carry a stale "still running" observation.
                output = self._limit_output_length(output + '\n' + await session.get_incremental_output())
        except AgentBayTransportError as error:
            if getattr(self, '_require_restorable_turns', False):
                raise UnrestorableTurnError(
                    f'Could not prove turn quiescence: {error}') from error
            self._turn_work = None
            self._event('state_probe_failed', reason=type(error).__name__, message=str(error))
        return timeout, output

    async def _wait_for_restorable_turn(self, session, initial_work):
        """Wait until a filesystem checkpoint covers all mutable task state."""
        deadlines = [
            self._sampling_deadline,
            time.monotonic() + self._branch_idle_wait_timeout_sec,
        ]
        if self._restorable_turn_timeout_sec is not None:
            deadlines.append(time.monotonic() + self._restorable_turn_timeout_sec)
        deadline = min(deadlines)
        work = list(initial_work)
        self._event('restorable_turn_wait_started', processes=work,
                    timeout_sec=max(0.0, deadline - time.monotonic()))
        while work:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._event('unrestorable_turn', reason='processes_did_not_quiesce',
                            processes=work)
                raise UnrestorableTurnError(
                    'Turn still has live process state at the checkpoint boundary: '
                    f'{work!r}')
            await asyncio.sleep(min(self._restorable_poll_interval_sec, remaining))
            work = await self._pane_work(session)
        self._event('restorable_turn_ready')
        return work

    async def _save_checkpoint(self, branches, index, session, sample_id):
        started = time.monotonic()
        cwd = await self._cwd(session.environment)
        work = getattr(self, '_turn_work', None)
        if work is None:
            work = await self._pane_work(session)
        if work:
            if getattr(self, '_require_restorable_turns', False):
                raise UnrestorableTurnError(
                    'Refusing a filesystem-only checkpoint with live process state: '
                    f'{work!r}')
            self._event('checkpoint_deferred', sample_id=sample_id, processes=work,
                        reason='continue_in_live_branch', branch_index=index,
                        wall_seconds=time.monotonic() - started)
            return ArtifactCheckpoint(None, cwd, sample_id)
        image = f'harbor-artifact-{branches.token}-{sample_id}:latest'
        self._checkpoint_images.add(image)
        await self._command(
            f'sudo docker commit --pause=true {shlex.quote(branches.branch_containers[index])} '
            f'{shlex.quote(image)}', timeout=600,
        )
        checkpoint = ArtifactCheckpoint(
            image, cwd, sample_id, getattr(session, '_tmux_prefix_pending', False))
        self._event('checkpoint_saved', sample_id=sample_id, image=image, cwd=cwd,
                    scope='filesystem', process_memory_restored=False, pane_work=[],
                    wall_seconds=time.monotonic() - started)
        return checkpoint

    async def _fork_checkpoint(self, branches, index, checkpoint, hostname):
        started = time.monotonic()
        await self._preserve_completed_live_slot(branches, index)
        branch = shlex.quote(branches.branch_containers[index])
        await self._command(f'sudo docker rm -f {branch}')
        await self._command(
            f'sudo docker run -d --name {branch} --hostname {shlex.quote(hostname)} '
            f'--network {shlex.quote(branches.network_mode)} -it --restart no '
            f'{shlex.quote(checkpoint.image)}'
        )
        self._live_images[index] = checkpoint.image
        session = await self._open_session(branches, index, checkpoint.cwd)
        session._tmux_prefix_pending = checkpoint.tmux_prefix_pending
        self._event('checkpoint_loaded', sample_id=checkpoint.sample_id,
                    image=checkpoint.image, cwd=checkpoint.cwd, branch_index=index,
                    prefix_commands_reexecuted=0, wall_seconds=time.monotonic() - started)
        return session

    async def _preserve_completed_live_slot(self, branches, index):
        """Move a terminal live container out of a slot before slot reuse."""
        for candidate in getattr(self, '_completed_candidates', []):
            if candidate.get('live_branch_index') != index:
                continue
            source = branches.branch_containers[index]
            saved = f'{source}-completed-{candidate["turns"][-1].sample_id}'
            # The slot can already be paused as the previous incumbent.
            paused = await self._command(
                'sudo docker inspect -f ' + shlex.quote('{{.State.Paused}}')
                + ' ' + shlex.quote(source))
            if paused.strip() != 'true':
                await self._environment._pause_branch_parent(source)
            await self._command(
                f'sudo docker rename {shlex.quote(source)} {shlex.quote(saved)}')
            candidate.pop('live_branch_index')
            candidate['live_container'] = saved
            candidate['live_image'] = self._live_images[index]
            self._saved_live_containers.add(saved)
            self._event('completed_live_container_saved',
                        candidate_id=candidate['candidate_id'], container=saved,
                        process_memory_preserved=True)

    async def _collect_checkpoints(self, checkpoints):
        live_keep = {candidate['live_container'] for candidate in
                     getattr(self, '_completed_candidates', []) if 'live_container' in candidate}
        # Evicted terminal alternatives should not retain an entire VM's RAM
        # until the end of a long search.
        for container in getattr(self, '_saved_live_containers', set()) - live_keep:
            await self._command(f'sudo docker rm -f {shlex.quote(container)}')
            self._saved_live_containers.discard(container)
        keep = {c.image for c in checkpoints if c.image is not None} | set(self._live_images.values())
        keep.update(candidate['checkpoints'][-1].image
                    for candidate in getattr(self, '_completed_candidates', []))
        keep.update(candidate['live_image'] for candidate in
                    getattr(self, '_completed_candidates', []) if 'live_image' in candidate)
        stale = self._checkpoint_images - keep
        if stale:
            result = await self._environment._vm_exec(
                'sudo docker image rm -f ' + ' '.join(shlex.quote(s) for s in sorted(stale)),
                timeout_sec=120,
            )
            if result.return_code == 0:
                self._checkpoint_images.difference_update(stale)
            else:
                self._event('checkpoint_cleanup_warning', stderr=result.stderr)

    async def _promote(self, branches, index):
        # The selected container may originate at any saved turn, not the root.
        image = self._live_images[index]
        image_id = await self._command('sudo docker image inspect -f ' + shlex.quote('{{.Id}}')
                                       + ' ' + shlex.quote(image))
        selected_set = replace(branches, snapshot_image=image, snapshot_image_id=image_id)
        self._environment._active_branch_set = selected_set
        await self._environment.promote_branch(selected_set, index)

    def _retain(self, turns, checkpoints, index):
        self._retained = self._state(list(turns))
        self._retained_checkpoints = list(checkpoints)
        self._retained_index = index
        self._incumbent_dirty = False
        data = {
            'stage': self._stage,
            'selected_sample_ids': [t.sample_id for t in turns],
            'checkpoint': checkpoints[-1].image,
            'live_state_required': checkpoints[-1].image is None,
            'forkable_prefix_lengths': self._cut_points(turns, checkpoints),
            'turns': [{'sample_id': t.sample_id, 'input_prompt': t.input_prompt,
                       'response': t.response.content, 'observation': t.observation,
                       'pending_completion_after': t.pending_completion_after,
                       'terminal': t.terminal} for t in turns],
        }
        path = self.logs_dir / 'accepted_state.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(data), encoding='utf-8')
        temporary.replace(path)

    def _archive_completed(self, turns, checkpoints, live_index=None):
        if not getattr(self, '_final_candidate_selection', False):
            return
        if (not turns or not turns[-1].terminal
                or (checkpoints[-1].image is None and live_index is None)):
            return
        ids = [turn.sample_id for turn in turns]
        if any(candidate['sample_ids'] == ids for candidate in self._completed_candidates):
            return
        self._completed_candidate_count = getattr(self, '_completed_candidate_count', 0) + 1
        fingerprint = candidate_fingerprint(turns)
        duplicate = next((candidate for candidate in self._completed_candidates
                          if candidate.get('fingerprint') == fingerprint), None)
        if duplicate is not None:
            duplicate['duplicate_count'] = duplicate.get('duplicate_count', 1) + 1
            self._event('completed_candidate_duplicate',
                        candidate_id=f'completed-{turns[-1].sample_id}',
                        duplicate_of=duplicate['candidate_id'], fingerprint=fingerprint,
                        selected_sample_ids=ids)
            return
        candidate = dict(candidate_id=f'completed-{turns[-1].sample_id}', sample_ids=ids,
                         turns=list(turns), checkpoints=list(checkpoints),
                         fingerprint=fingerprint, duplicate_count=1)
        if checkpoints[-1].image is None:
            candidate['live_branch_index'] = live_index
        self._completed_candidates.append(candidate)
        self._completed_candidate_unique_count = getattr(
            self, '_completed_candidate_unique_count', 0) + 1
        # Preserve the first completed result and a rolling window of alternatives.
        if len(self._completed_candidates) > self._completed_candidate_limit:
            removed = self._completed_candidates.pop(1)
            self._event('completed_candidate_evicted', candidate_id=removed['candidate_id'])
        self._event('completed_candidate_saved', candidate_id=candidate['candidate_id'],
                    selected_sample_ids=ids, image=checkpoints[-1].image,
                    fingerprint=fingerprint,
                    evidence=candidate_evidence(candidate['candidate_id'], turns))

    async def _select_completed(self, root_chat, task, branches, hostname, responses):
        if not getattr(self, '_final_candidate_selection', False) or not self._completed_candidates:
            return
        incumbent_ids = [turn.sample_id for turn in self._retained.turns]
        options = [dict(candidate_id='incumbent', turns=self._retained.turns)]
        options.extend(candidate for candidate in self._completed_candidates
                       if candidate['sample_ids'] != incumbent_ids)
        if len(options) == 1:
            return
        shuffled = list(options)
        random.Random(self._seed(self._stage, 997)).shuffle(shuffled)
        evidence = [candidate_evidence(item['candidate_id'], item['turns']) for item in shuffled]
        started = time.monotonic()
        try:
            async with asyncio.timeout(self._selector_timeout_sec):
                decision, usage = await select_candidate(
                    root_chat._model, task, evidence, seed=self._seed(self._stage, 998),
                    timeout=self._selector_timeout_sec)
            responses.append(LLMResponse(
                content=json.dumps(decision), model_name=root_chat._model.model_name,
                usage=UsageInfo(prompt_tokens=usage.get('prompt_tokens', 0),
                                completion_tokens=usage.get('completion_tokens', 0),
                                cache_tokens=0, cost_usd=0.0)))
            selected = next(item for item in options if item['candidate_id'] == decision['selected_candidate'])
            if selected['candidate_id'] != 'incumbent':
                if 'live_branch_index' in selected:
                    index = selected['live_branch_index']
                elif 'live_container' in selected:
                    index = 1 - self._retained_index
                    await self._preserve_completed_live_slot(branches, index)
                    destination = branches.branch_containers[index]
                    await self._command(f'sudo docker rm -f {shlex.quote(destination)}')
                    await self._command(
                        f'sudo docker rename {shlex.quote(selected["live_container"])} '
                        f'{shlex.quote(destination)}')
                    self._saved_live_containers.discard(selected['live_container'])
                    self._live_images[index] = selected['live_image']
                else:
                    index = 1 - self._retained_index
                    await self._fork_checkpoint(branches, index, selected['checkpoints'][-1], hostname)
                self._retain(selected['turns'], selected['checkpoints'], index)
            self._final_selection = decision
            self._event('final_candidate_selected', **decision,
                        candidates=[item['candidate_id'] for item in options], usage=usage,
                        wall_seconds=time.monotonic() - started)
        except (TimeoutError, ValueError, KeyError, httpx.HTTPError, RuntimeError) as error:
            self._event('final_selector_failed', reason=type(error).__name__, message=str(error),
                        kept='incumbent', wall_seconds=time.monotonic() - started)

    def _record_interrupted_turn(self, turn, session, error, output):
        turn.complete = turn.terminal = turn.pending_completion_after = False
        turn.timeout_occurred = False
        turn.terminal_output = output
        turn.observation = (
            f'Execution was interrupted ({type(error).__name__}). The current container '
            'and its files have been retained. Some commands in the last batch may have '
            'executed. Inspect the visible state and continue from it; do not blindly '
            'repeat the whole batch.\n' + output)
        details = dict(exception_type=type(error).__name__, message=str(error),
                       sample_id=turn.sample_id)
        self._execution_errors.append(details)
        self._event('execution_interrupted_kept_live', **details)
        self._event('sample', sample_id=turn.sample_id, seed=turn.seed,
                    branch=getattr(getattr(session, 'environment', None), 'session_id', 'retained'),
                    input_prompt=turn.input_prompt, response=turn.response.content,
                    reasoning_content=turn.response.reasoning_content,
                    completion_token_ids=turn.response.completion_token_ids,
                    base_logprobs=turn.base_logprobs, proposal_logprobs=turn.proposal_logprobs,
                    observation=turn.observation, terminal_output=output,
                    terminal=False, pending_completion_after=False,
                    timeout_occurred=False, action_interrupted=True)

    async def _extend_saved(self, turns, checkpoints, horizon, index, session,
                            root_chat, root_prompt, seed, responses, retain,
                            target_tokens=None):
        turns, checkpoints = list(turns), list(checkpoints)
        chat, prompt, pending = self._context_for_state(root_chat, root_prompt, turns)
        invalid_attempts = 0
        max_invalid_attempts = getattr(self, '_incumbent_generation_attempts', 2) if retain else 2
        def needs_extension():
            if len(turns) >= horizon:
                return False
            return target_tokens is None or self._token_count(turns) < target_tokens

        while needs_extension():
            self._require_sampling_budget('before_generation')
            if retain:
                self._incumbent_phase = 'generation'
                self._incumbent_session = session
            started = time.monotonic()
            generated = False
            sampling_temperature = (
                getattr(self, '_incumbent_temperature', 1.0) if retain
                else getattr(self, '_proposal_temperature', 0.5)
            )
            self._active_sampling_temperature = sampling_temperature
            try:
                generation_seed = (
                    seed + len(turns) + invalid_attempts * 10000019
                ) % (2**31 - 1)
                turn = await self._run_with_sampling_budget(
                    self._propose_next_turn(chat, prompt, generation_seed),
                    'generation',
                )
                generated = True
            finally:
                self._event('model_generation', completed=generated, incumbent=retain,
                            sampling_temperature=sampling_temperature,
                            output_tokens=len(turn.response.completion_token_ids or []) if generated else 0,
                            wall_seconds=time.monotonic() - started)
            responses.append(turn.response)
            status = (turn.response.extra or {}).get('generation_status', 'complete')
            if status != 'complete':
                self._event('generation_incomplete', sample_id=turn.sample_id, status=status,
                            output_tokens=len(turn.response.completion_token_ids or []),
                            incumbent=retain, discarded=True, agent_step=len(turns),
                            seed=generation_seed, input_prompt=turn.input_prompt,
                            reasoning_content=turn.response.reasoning_content,
                            completion_token_ids=turn.response.completion_token_ids,
                            base_logprobs=turn.base_logprobs,
                            proposal_logprobs=turn.proposal_logprobs,
                            context_budget=(turn.response.extra or {}).get('context_budget'))
                invalid_attempts += 1
                if invalid_attempts >= max_invalid_attempts:
                    raise IncompleteGenerationError(f'{invalid_attempts} consecutive generations ended without an action')
                # Reconstruct only completed turns; no error/no-op turn or new snapshot.
                chat, prompt, pending = self._context_for_state(root_chat, root_prompt, turns)
                continue
            if turn.feedback and 'ERROR:' in turn.feedback:
                self._event(
                    'generation_invalid_action', sample_id=turn.sample_id,
                    reason=turn.feedback,
                    output_tokens=len(turn.response.completion_token_ids or []),
                    incumbent=retain, discarded=True, agent_step=len(turns),
                    seed=generation_seed, input_prompt=turn.input_prompt,
                    reasoning_content=turn.response.reasoning_content,
                    completion_token_ids=turn.response.completion_token_ids,
                    base_logprobs=turn.base_logprobs,
                    proposal_logprobs=turn.proposal_logprobs,
                    context_budget=(turn.response.extra or {}).get('context_budget'),
                )
                invalid_attempts += 1
                if invalid_attempts >= max_invalid_attempts:
                    raise InvalidActionGenerationError(
                        f'{invalid_attempts} consecutive generations produced invalid actions')
                # A parser-invalid no-op is not an agent state or MH candidate.
                chat, prompt, pending = self._context_for_state(
                    root_chat, root_prompt, turns)
                continue
            invalid_attempts = 0
            self._require_sampling_budget('before_action')
            self._turn_work = None
            if retain:
                self._incumbent_phase = 'action'
                self._incumbent_dirty = (not (turn.feedback and 'ERROR:' in turn.feedback) and
                                         any(command.keystrokes for command in turn.commands))
                self._pending_action_turn = turn
            started = time.monotonic()
            executed = False
            try:
                prompt, pending, terminal = await self._run_with_sampling_budget(
                    self._advance_turn_in_branch(turn, session, pending),
                    'action',
                )
                executed = True
            except RuntimeError as error:
                if not retain or not getattr(self, '_preserve_live_on_action_error', False):
                    raise
                if len(self._execution_errors) >= 3:
                    raise
                async with asyncio.timeout(30):
                    output = await session.get_incremental_output()
                self._record_interrupted_turn(turn, session, error, output)
                prompt, pending, terminal = turn.observation, False, False
                # Rebuild context with the observed interrupted action, preserving files.
                chat, _, _ = self._context_for_state(root_chat, root_prompt, turns + [turn])
            finally:
                self._event('turn_execution', sample_id=turn.sample_id, incumbent=retain,
                            completed=executed, command_count=len(turn.commands),
                            empty_input=all(not c.keystrokes for c in turn.commands),
                            wall_seconds=time.monotonic() - started)
            turns.append(turn)
            # Execution and observation are complete. A failed commit must not
            # erase this turn or roll back its files; the live branch owns them.
            checkpoints.append(ArtifactCheckpoint(None, checkpoints[-1].cwd, turn.sample_id))
            if retain:
                self._retain(turns, checkpoints, index)
                self._incumbent_phase = 'checkpoint'
            try:
                checkpoints[-1] = await self._save_checkpoint(
                    self._branches, index, session, turn.sample_id)
            except AgentBayTransportError as error:
                if getattr(self, '_require_restorable_turns', False):
                    raise UnrestorableTurnError(
                        f'Checkpoint transport failed after action {turn.sample_id}: '
                        f'{error}') from error
                self._event('checkpoint_deferred', sample_id=turn.sample_id,
                            reason='checkpoint_transport_failure', branch_index=index,
                            message=str(error))
            except (Exception, asyncio.CancelledError):
                self._event('checkpoint_deferred', sample_id=turn.sample_id,
                            reason='checkpoint_interrupted_after_execution', branch_index=index)
                raise
            if retain:
                self._retain(turns, checkpoints, index)
                self._incumbent_phase = 'idle'
            if terminal:
                self._archive_completed(turns, checkpoints)
                break
        return turns, checkpoints

    async def _search_saved(self, branches, root_chat, root_prompt, hostname, session, responses):
        turns = self._retained.turns
        checkpoints = self._retained_checkpoints
        selected_index = self._retained_index
        # ``block_num`` is the configured number of trajectory blocks.  It was
        # previously recorded only as metadata, so a run with max_turns set to
        # a very large value could continue past the requested block budget
        # until the wall-clock timeout.  Count completed stages explicitly.
        while (len(turns) < self._max_episodes and
               (self._block_num is None or self._stage < self._block_num)):
            # The paper advances a fixed number of generated tokens per stage.
            # Environment actions still provide the executable boundary, so a
            # stage may end just after the token budget is crossed.
            stage_start_tokens = self._token_count(turns)
            token_mode = getattr(self, '_token_block_mode', False)
            target_tokens = stage_start_tokens + self._block_size if token_mode else None
            horizon = (self._max_episodes if token_mode
                       else min(len(turns) + self._block_size, self._max_episodes))
            self._stage += 1
            started = time.monotonic()
            turns, checkpoints = await self._extend_saved(
                turns, checkpoints, horizon, selected_index, session, root_chat, root_prompt,
                self._seed(self._stage, 0), responses, True, target_tokens,
            )
            accepts = 0
            attempts = 0
            failures = 0
            while attempts < self._mcmc_steps:
                iteration = attempts
                self._require_sampling_budget('before_mcmc_proposal')
                proposal_budget = self._proposal_budget_sec()
                if (proposal_budget is not None
                        and self._proposal_spent_sec >= proposal_budget):
                    self._event('mcmc_deferred', reason='proposal_budget_reserved_for_incumbent',
                                proposal_wall_seconds=self._proposal_spent_sec,
                                proposal_budget_sec=proposal_budget, iteration=iteration)
                    break
                if self._defer_mcmc_while_busy and checkpoints[-1].image is None:
                    self._event('mcmc_deferred', reason='incumbent_requires_live_state',
                                iteration=iteration, selected_sample_ids=[t.sample_id for t in turns])
                    break
                cuts = self._proposal_cut_points(turns, checkpoints)
                cut = self._choose_cut(cuts, turns)
                proposal_started = time.monotonic()
                other = 1 - selected_index
                try:
                    allowance = self._proposal_allowance_sec()
                    async with asyncio.timeout(allowance):
                        await self._environment._pause_branch_parent(branches.branch_containers[selected_index])
                        proposed_session = await self._fork_checkpoint(branches, other, checkpoints[cut], hostname)
                        self._event('prefix_reused', cut_point=cut, checkpoint=checkpoints[cut].image,
                                    context_sample_ids=[t.sample_id for t in turns[:cut]],
                                    prefix_commands_reexecuted=0)
                        proposed, proposed_checkpoints = await self._extend_saved(
                            turns[:cut], checkpoints[:cut + 1], horizon, other, proposed_session,
                            root_chat, root_prompt, self._seed(self._stage, iteration + 1 + failures * self._mcmc_steps),
                            responses, False, target_tokens,
                        )
                except (RuntimeError, TimeoutError) as error:
                    failures += 1
                    self._event('proposal_failed', iteration=iteration, cut_point=cut,
                                reason=type(error).__name__, message=str(error),
                                current_sample_ids=[t.sample_id for t in turns],
                                proposal_wall_seconds=time.monotonic() - proposal_started)
                    await self._environment._unpause_branch_parent(branches.branch_containers[selected_index])
                    if failures >= 2:
                        break
                    continue
                finally:
                    self._proposal_spent_sec += time.monotonic() - proposal_started
                current, candidate = self._state(turns), self._state(proposed)
                proposed_cuts = self._proposal_cut_points(proposed, proposed_checkpoints)
                current_cut_distribution = self._cut_distribution(cuts, turns)
                proposed_cut_distribution = self._cut_distribution(proposed_cuts, proposed)
                cut_correction = cut_log_correction(
                    cut, current_cut_distribution, proposed_cut_distribution)
                current_repeats = self._repetitions(turns, checkpoints)
                proposed_repeats = self._repetitions(proposed, proposed_checkpoints)
                # The proposal chooses among restorable boundaries, not all turns.
                if target_tokens is None:
                    current_suffix_tokens, proposed_suffix_tokens = len(cuts), len(proposed_cuts)
                else:
                    current_suffix_tokens = max(1, self._token_count(turns) - self._token_count(turns[:cut]))
                    proposed_suffix_tokens = max(1, self._token_count(proposed) - self._token_count(proposed[:cut]))
                if (getattr(self, '_length_normalize_scores', False)
                        and target_tokens is not None):
                    current_base, current_prop, current_suffix_tokens = self._suffix_scores(turns, cut)
                    proposed_base, proposed_prop, proposed_suffix_tokens = self._suffix_scores(proposed, cut)
                    power_ratio = length_normalized_log_acceptance(
                        current, candidate, self._fixed_alpha,
                        len(cuts), len(proposed_cuts),
                        max(1, current_suffix_tokens), max(1, proposed_suffix_tokens),
                        reference_tokens=self._block_size,
                        current_base_score=current_base,
                        current_proposal_score=current_prop,
                        proposed_base_score=proposed_base,
                        proposed_proposal_score=proposed_prop)
                else:
                    if (not token_mode
                            and getattr(self, '_trajectory_score_mode', 'token_sum') == 'turn_mean'):
                        power_ratio = (
                            self._step_suffix_weight(proposed, cut)
                            - self._step_suffix_weight(turns, cut)
                            + cut_correction
                        )
                    else:
                        power_ratio = checkpoint_log_acceptance(current, candidate, self._fixed_alpha,
                                                                current_suffix_tokens, proposed_suffix_tokens)
                if token_mode or getattr(self, '_trajectory_score_mode', 'token_sum') != 'turn_mean':
                    # Replace the legacy uniform/count correction with the actual kernel.
                    old_correction = (
                        math.log(len(cuts)) - math.log(len(proposed_cuts))
                        if getattr(self, '_length_normalize_scores', False) and target_tokens is not None
                        else math.log(current_suffix_tokens) - math.log(proposed_suffix_tokens))
                    power_ratio += cut_correction - old_correction
                repeat_delta = repetition_adjustment(self._repetition_penalty,
                                                     len(current_repeats), len(proposed_repeats))
                ratio = power_ratio + repeat_delta
                uniform = math.log(max(self._rng.random(), 1e-300))
                accepted = uniform < min(0.0, ratio)
                attempts += 1
                self._event(
                    'proposal', iteration=iteration, cut_point=cut, horizon=horizon,
                    current_length=len(turns), proposed_length=len(proposed),
                    current_base=current.cumulative_base_score,
                    proposed_base=candidate.cumulative_base_score,
                    current_proposal=current.cumulative_proposal_score,
                    proposed_proposal=candidate.cumulative_proposal_score,
                    log_acceptance_ratio=ratio, log_uniform=uniform, accepted=accepted,
                    power_log_acceptance_ratio=power_ratio,
                    score_mode=(
                        'suffix_geomean_fixed_token_block'
                        if getattr(self, '_length_normalize_scores', False) and target_tokens is not None
                        else ('turn_mean_trajectory' if not token_mode
                              and getattr(self, '_trajectory_score_mode', 'token_sum') == 'turn_mean'
                              else 'cumulative_sum')),
                    repetition_penalty=self._repetition_penalty,
                    repetition_policy=REPETITION_POLICY,
                    repetition_log_adjustment=repeat_delta,
                    current_repetition_matches=current_repeats,
                    proposed_repetition_matches=proposed_repeats,
                    current_cut_points=cuts, proposed_cut_points=proposed_cuts,
                    forward_cut_probability=current_cut_distribution[cut],
                    reverse_cut_probability=proposed_cut_distribution.get(cut, 0),
                    cut_log_correction=cut_correction,
                    current_forkable_prefix_lengths=self._cut_points(turns, checkpoints),
                    proposed_forkable_prefix_lengths=self._cut_points(proposed, proposed_checkpoints),
                    stage_start_tokens=stage_start_tokens, target_tokens=target_tokens,
                    current_token_count=self._token_count(turns),
                    proposed_token_count=self._token_count(proposed),
                    current_sample_ids=[t.sample_id for t in turns],
                    proposed_sample_ids=[t.sample_id for t in proposed],
                    proposal_wall_seconds=time.monotonic() - proposal_started,
                )
                if accepted:
                    turns, checkpoints = proposed, proposed_checkpoints
                    selected_index, session = other, proposed_session
                    self._retain(turns, checkpoints, selected_index)
                    accepts += 1
                else:
                    await self._environment._unpause_branch_parent(branches.branch_containers[selected_index])
                await self._collect_checkpoints(checkpoints)
            row = dict(stage=self._stage, horizon=horizon, total_turns=len(turns),
                       block_size_tokens=self._block_size,
                       stage_start_tokens=stage_start_tokens,
                       target_tokens=target_tokens,
                       total_tokens=self._token_count(turns),
                       terminal=turns[-1].terminal, accepts=accepts, mh_attempts=attempts,
                       proposal_failures=failures,
                       acceptance_rate=accepts / attempts if attempts else None, cut_start=0,
                       forkable_prefix_lengths=self._cut_points(turns, checkpoints),
                       selected_sample_ids=[t.sample_id for t in turns],
                       model_calls=len(responses), stage_wall_seconds=time.monotonic() - started,
                       speculative_environment_calls=self._speculative_environment_calls,
                       prefix_commands_reexecuted=0)
            self._diagnostics.append(row)
            self._event('stage_selected', **row)
            if turns[-1].terminal:
                break

    async def _sample_cumulative(self, root_prompt, chat):
        environment = self._environment
        root_chat = _clone_chat(chat)
        self._checkpoint_images = set()
        self._stop_reason = 'completed'
        self._sampling_error = None
        self._execution_errors = []
        self._completed_candidates = []
        self._completed_candidate_count = 0
        self._completed_candidate_unique_count = 0
        self._final_selection = None
        self._saved_live_containers = set()
        self._proposal_spent_sec = 0.0
        self._incumbent_phase = 'idle'
        responses = []
        hostname = await environment._inspect_branch_parent_hostname(environment._container_name)
        cwd = await self._cwd(environment)
        branches = self._branches = await environment.create_branch_set(
            2,
            idle_tmux_session=(
                self.name() if getattr(self, '_require_restorable_turns', False)
                else None
            ),
        )
        self._checkpoint_images.add(branches.snapshot_image)
        self._live_images = {0: branches.snapshot_image, 1: branches.snapshot_image}
        root = ArtifactCheckpoint(branches.snapshot_image, cwd, 0)
        self._retain([], [root], 0)
        fatal_error = None
        self._event('root_snapshot', snapshot=branches.token, initial_messages=root_chat.messages,
                    root_prompt=root_prompt, cwd=cwd, restore_method='per_turn_filesystem_checkpoint',
                    version=self.version(), cut_policy=(
                        'policy_token_mass_bucketed_to_restorable_boundary'
                        if getattr(self, '_cut_distribution_mode', 'boundary_mixture')
                        == 'policy_token_mass'
                        else 'full_support_recent_mixture'),
                    cut_distribution_mode=getattr(
                        self, '_cut_distribution_mode', 'boundary_mixture'),
                    recent_cut_probability=getattr(self, '_recent_cut_probability', 0.9),
                    recent_cut_limit=getattr(self, '_recent_cut_limit', 4),
                    process_memory_restored=False, alpha=self._fixed_alpha,
                    proposal_temperature=self._proposal_temperature,
                    block_size=self._block_size, block_num=self._block_num,
                    mcmc_steps=self._mcmc_steps,
                    max_turns=self._max_episodes, sampling_budget_sec=self._sampling_budget_sec,
                    sampling_boundary_reserve_sec=self._sampling_boundary_reserve_sec,
                    defer_mcmc_while_busy=self._defer_mcmc_while_busy,
                    target=self._sampling_target(),
                    token_block_mode=getattr(self, '_token_block_mode', False),
                    trajectory_score_mode=getattr(self, '_trajectory_score_mode', 'token_sum'),
                    length_normalize_scores=getattr(self, '_length_normalize_scores', False),
                    repetition_penalty=self._repetition_penalty,
                    repetition_policy=REPETITION_POLICY,
                    proposal_failure_policy=getattr(
                        self, '_proposal_failure_policy_name',
                        'keep_incumbent_continue'),
                    max_proposal_failures_per_stage=getattr(
                        self, '_max_proposal_failures_per_stage', 2),
                    mcmc_step_accounting=getattr(
                        self, '_mcmc_step_accounting', 'successful_proposal_decisions'),
                    incomplete_generation_policy='discard_attempt_retry_same_prefix',
                    invalid_action_policy='discard_attempt_retry_same_prefix',
                    max_consecutive_incomplete_generations=getattr(self, '_incumbent_generation_attempts', 2),
                    max_consecutive_invalid_generations=getattr(self, '_incumbent_generation_attempts', 2),
                    max_proposal_generation_attempts=2,
                    completed_candidate_limit=getattr(self, '_completed_candidate_limit', 0),
                    final_candidate_selection=getattr(self, '_final_candidate_selection', False),
                    proposal_timeout_sec=getattr(self, '_proposal_timeout_sec', 600),
                    proposal_budget_fraction=getattr(self, '_proposal_budget_fraction', 1.0))
        try:
            try:
                self._sampling_deadline = (
                    None if self._sampling_budget_sec is None else
                    time.monotonic() + self._sampling_budget_sec
                    - self._sampling_boundary_reserve_sec
                )
                async with asyncio.timeout(self._sampling_budget_sec):
                    session = await self._open_session(branches, 0, cwd)
                    await self._search_saved(branches, root_chat, root_prompt, hostname, session, responses)
                    self._stop_reason = 'terminal' if self._retained.turns[-1].terminal else 'max_turns'
            except (Exception, asyncio.CancelledError) as error:
                self._stop_reason = type(error).__name__
                self._event('sampling_interrupted', reason=self._stop_reason, message=str(error),
                            incumbent_phase=self._incumbent_phase,
                            incumbent_partial_action=self._incumbent_dirty,
                            selected_sample_ids=[t.sample_id for t in self._retained.turns])
                if not self._retained.turns:
                    raise
                if not isinstance(error, TimeoutError):
                    fatal_error = error
                if self._incumbent_phase == 'action' and not self._incumbent_dirty:
                    # An interrupted poll sent no input. Preserve running work
                    # and record its latest output without inventing a completed turn.
                    try:
                        async with asyncio.timeout(30):
                            output = await self._incumbent_session.get_incremental_output()
                        self._event('interrupted_poll_kept_live',
                                    terminal_output=self._limit_output_length(output))
                    except (Exception, asyncio.CancelledError) as refresh_error:
                        self._event('interrupted_poll_kept_live',
                                    refresh_error=type(refresh_error).__name__)
            selected_index = self._retained_index
            if self._incumbent_dirty and getattr(self, '_preserve_live_on_action_error', False):
                turn = self._pending_action_turn
                self._record_interrupted_turn(
                    turn, self._incumbent_session,
                    fatal_error or TimeoutError('Action interrupted at sampling deadline'), '')
                self._retain(self._retained.turns + [turn], self._retained_checkpoints + [
                    ArtifactCheckpoint(None, self._retained_checkpoints[-1].cwd, turn.sample_id)
                ], selected_index)
            if self._incumbent_dirty:
                selected_index = 1 - selected_index
                saved_length = max(i for i, checkpoint in enumerate(self._retained_checkpoints)
                                   if checkpoint.image is not None)
                self._event('interrupted_extension_rollback', retained_turns=len(self._retained.turns),
                            restored_turns=saved_length, reason='partial_nonempty_action')
                self._retain(self._retained.turns[:saved_length],
                             self._retained_checkpoints[:saved_length + 1], selected_index)
                await self._fork_checkpoint(branches, selected_index,
                                            self._retained_checkpoints[-1], hostname)
            await self._select_completed(root_chat, getattr(self, '_task_instruction', root_prompt),
                                         branches, hostname, responses)
            selected_index = self._retained_index
            await environment._unpause_branch_parent(branches.branch_containers[selected_index])
            await self._promote(branches, selected_index)
            self._event('environment_promoted', branch_index=selected_index,
                        selected_sample_ids=[t.sample_id for t in self._retained.turns],
                        stop_reason=self._stop_reason)
            if fatal_error is not None:
                # Cancellation must still reach Harbor. An ordinary sampling
                # error, however, does not invalidate completed actions in the
                # successfully promoted environment. Publish that exact state
                # and let the independent verifier evaluate its artifacts.
                # An unrestorable turn is different: scoring an older snapshot
                # would silently relabel an infrastructure failure as a task
                # failure. Always propagate it, even when a prior prefix was
                # restored successfully for cleanup.
                if (isinstance(fatal_error, (asyncio.CancelledError,
                                             UnrestorableTurnError))
                        or getattr(self, '_propagate_sampling_errors', False)
                        or not self._retained.turns):
                    raise fatal_error
                self._sampling_error = dict(
                    exception_type=type(fatal_error).__name__, message=str(fatal_error),
                    incumbent_phase=self._incumbent_phase,
                    selected_sample_ids=[t.sample_id for t in self._retained.turns],
                )
                self._event('retained_state_ready_for_scoring', **self._sampling_error)
            return self._retained
        finally:
            _charge_response_usage(chat, responses)
            for container in self._saved_live_containers:
                await self._command(f'sudo docker rm -f {shlex.quote(container)}')
            active = environment._active_branch_set
            if active is not None and active.token == branches.token:
                await asyncio.shield(environment.discard_branch_set(active))
            self._live_images = {}
            self._completed_candidates = []
            await self._collect_checkpoints([])

    async def _run_agent_loop(self, initial_prompt, chat, original_instruction=''):
        self._task_instruction = original_instruction or initial_prompt
        self._sample_serial = 0
        self._rng = random.Random(self._sampling_seed)
        self._publishing = False
        self._retained_state_published = False
        self._selected_state = await self._sample_cumulative(initial_prompt, chat)
        self._publish_index = 0
        self._publishing = True
        original_max = self._max_episodes
        live_session = self._session
        self._session = RecordedPublicationSession()
        self._max_episodes = len(self._selected_state.turns)
        started = time.monotonic()
        self._event('publication_started', turns=len(self._selected_state.turns),
                    mode='recorded_turns_only')
        try:
            await Terminus2._run_agent_loop(self, initial_prompt, chat, original_instruction)
            self._retained_state_published = self._publish_index == len(self._selected_state.turns)
            self._event('publication_completed', recorded_turns=len(self._selected_state.turns),
                        published_turns=self._publish_index, complete=self._retained_state_published,
                        wall_seconds=time.monotonic() - started, remote_calls=0)
        finally:
            self._session = live_session
            self._max_episodes = original_max
            self._publishing = False
