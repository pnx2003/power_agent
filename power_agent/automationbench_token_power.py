"""Exact generated-token trajectory MCMC for AutomationBench's in-memory world."""

from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from power_agent.automationbench_power import (
    AutomationBenchPowerRunner,
    CompletionSample,
    ProtocolError,
    TrajectoryTurn,
    build_assistant_message,
    call_tool,
    clone_world,
    parse_qwen_tool_response,
    trajectory_messages,
    world_fingerprint,
)


def token_cut_probability(
    cut: int, total_tokens: int, window: int, global_probability: float,
) -> float:
    if not 0 <= cut < total_tokens:
        return 0.0
    if not window:
        return 1.0 / total_tokens
    recent_start = max(0, total_tokens - window)
    return (global_probability / total_tokens
            + ((1.0 - global_probability) / (total_tokens - recent_start)
               if cut >= recent_start else 0.0))


@dataclass
class PartialResponse:
    token_ids: list[int] = field(default_factory=list)
    base_logprobs: list[float] = field(default_factory=list)
    proposal_logprobs: list[float] = field(default_factory=list)
    segment_seeds: list[int] = field(default_factory=list)
    prompt_tokens: int = 0
    model_requests: int = 0
    proposal_seconds: float = 0.0
    scoring_seconds: float = 0.0

    @property
    def base_score(self) -> float:
        return sum(self.base_logprobs)

    @property
    def proposal_score(self) -> float:
        return sum(self.proposal_logprobs)

    def append(self, sample: CompletionSample, seed: int) -> None:
        if not (len(sample.token_ids) == len(sample.base_logprobs) == len(sample.proposal_logprobs)):
            raise RuntimeError("generated token IDs and logprobs are misaligned")
        if not sample.token_ids or not all(
            math.isfinite(value) for value in sample.base_logprobs + sample.proposal_logprobs
        ):
            raise ProtocolError("empty or nonfinite generated token segment")
        self.token_ids.extend(sample.token_ids)
        self.base_logprobs.extend(sample.base_logprobs)
        self.proposal_logprobs.extend(sample.proposal_logprobs)
        self.segment_seeds.append(seed)
        self.prompt_tokens += sample.prompt_tokens
        self.model_requests += sample.model_requests
        self.proposal_seconds += sample.proposal_seconds
        self.scoring_seconds += sample.scoring_seconds

    def prefix(self, size: int) -> PartialResponse:
        return PartialResponse(
            token_ids=self.token_ids[:size],
            base_logprobs=self.base_logprobs[:size],
            proposal_logprobs=self.proposal_logprobs[:size],
            segment_seeds=self.segment_seeds[:1] if size else [],
        )

    def trace_record(self, decoder: Any) -> dict[str, Any]:
        return {
            "token_count": len(self.token_ids),
            "response_text": decoder(self.token_ids) if self.token_ids else "",
            "base_logprob_sum": self.base_score,
            "proposal_logprob_sum": self.proposal_score,
            "segment_seeds": self.segment_seeds,
        }


@dataclass
class TokenTrajectory:
    turns: list[TrajectoryTurn] = field(default_factory=list)
    partial: PartialResponse = field(default_factory=PartialResponse)

    @property
    def token_count(self) -> int:
        return sum(len(turn.token_ids) for turn in self.turns) + len(self.partial.token_ids)

    @property
    def base_score(self) -> float:
        return sum(turn.base_score for turn in self.turns) + self.partial.base_score

    @property
    def proposal_score(self) -> float:
        return sum(turn.proposal_score for turn in self.turns) + self.partial.proposal_score

    @property
    def terminal(self) -> bool:
        return bool(self.turns and self.turns[-1].terminal)

    def cut(self, token_offset: int) -> TokenTrajectory:
        if not 0 <= token_offset < self.token_count:
            raise ValueError("cut must precede at least one generated token")
        complete: list[TrajectoryTurn] = []
        remaining = token_offset
        for turn in self.turns:
            size = len(turn.token_ids)
            if remaining < size:
                partial = PartialResponse(
                    token_ids=turn.token_ids[:remaining],
                    base_logprobs=turn.base_logprobs[:remaining],
                    proposal_logprobs=turn.proposal_logprobs[:remaining],
                    segment_seeds=[turn.seed] if remaining else [],
                )
                return TokenTrajectory(complete, partial)
            complete.append(turn)
            remaining -= size
        return TokenTrajectory(complete, self.partial.prefix(remaining))


def token_log_acceptance_ratio(
    current: TokenTrajectory, proposed: TokenTrajectory, alpha: float,
    *, forward_cut_probability: float | None = None,
    reverse_cut_probability: float | None = None,
) -> float:
    if not current.token_count or not proposed.token_count:
        return -math.inf
    forward = forward_cut_probability if forward_cut_probability is not None else 1 / current.token_count
    reverse = reverse_cut_probability if reverse_cut_probability is not None else 1 / proposed.token_count
    if forward <= 0 or reverse <= 0:
        return -math.inf
    return (
        alpha * (proposed.base_score - current.base_score)
        + current.proposal_score
        - proposed.proposal_score
        + math.log(reverse)
        - math.log(forward)
    )


class ExactTokenAutomationBenchPowerRunner(AutomationBenchPowerRunner):
    """MCMC over exact model-token cuts; tool results enter prompts but not scores."""

    def __init__(
        self, *, block_count: int | None, max_output_tokens: int,
        exact_cut_window: int = 0, exact_global_cut_probability: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if (block_count is not None and block_count < 0) or max_output_tokens <= 0:
            raise ValueError("block_count must be nonnegative or None; max_output_tokens must be positive")
        if exact_cut_window < 0 or not 0 < exact_global_cut_probability <= 1:
            raise ValueError("invalid exact token cut mixture")
        self.block_count = block_count or None
        self.max_output_tokens = max_output_tokens
        self.exact_cut_window = exact_cut_window
        self.exact_global_cut_probability = exact_global_cut_probability

    def _draw_cut(self, rng: random.Random, token_count: int) -> tuple[int, float]:
        cuts = range(token_count)
        window = self.exact_cut_window
        global_probability = self.exact_global_cut_probability
        if window and rng.random() >= global_probability:
            cut = rng.randrange(max(0, token_count - window), token_count)
        else:
            cut = rng.randrange(token_count)
        return cut, token_cut_probability(cut, token_count, window, global_probability)

    def _completed_turn(
        self, partial: PartialResponse, world: Any, turn_index: int
    ) -> TrajectoryTurn:
        raw_text = self.sampler.decode(partial.token_ids)
        # Invalid tool syntax must never masquerade as a natural terminal.
        # Proposal ProtocolErrors consume an attempt and keep the incumbent;
        # incumbent errors are reported as errors by run_task.
        parsed = parse_qwen_tool_response(raw_text, self.tool_schemas)

        tool_messages: list[dict[str, Any]] = []
        for call in parsed.tool_calls:
            tool_messages.append({
                "role": "tool",
                "name": call["name"],
                "content": call_tool(self.api_functions, world, call),
            })
        checkpoint = clone_world(world)
        return TrajectoryTurn(
            response_text=raw_text,
            token_ids=partial.token_ids,
            base_logprobs=partial.base_logprobs,
            proposal_logprobs=partial.proposal_logprobs,
            assistant_message=build_assistant_message(parsed),
            tool_messages=tool_messages,
            tool_calls=parsed.tool_calls,
            terminal=not parsed.tool_calls,
            seed=partial.segment_seeds[0],
            world_after=checkpoint,
            world_sha256=world_fingerprint(checkpoint),
            prompt_tokens=partial.prompt_tokens,
            generation_tokens=len(partial.token_ids),
            model_requests=partial.model_requests,
            proposal_seconds=partial.proposal_seconds,
            scoring_seconds=partial.scoring_seconds,
        )

    async def _extend(
        self,
        state: TokenTrajectory,
        *,
        root_messages: list[dict[str, Any]],
        root_world: Any,
        horizon: int,
        task_index: int,
        stage: int,
        proposal: int,
    ) -> tuple[TokenTrajectory, dict[str, int | float]]:
        result = TokenTrajectory(list(state.turns), copy.deepcopy(state.partial))
        world = clone_world(result.turns[-1].world_after if result.turns else root_world)
        stats: dict[str, int | float] = {
            "model_requests": 0,
            "prompt_tokens": 0,
            "generation_tokens": 0,
            "proposal_seconds": 0.0,
            "scoring_seconds": 0.0,
            "cached_prompt_tokens": 0,
            "scoring_cached_prompt_tokens": 0,
        }
        while result.token_count < horizon and not result.terminal and len(result.turns) < self.max_steps:
            if len(result.partial.token_ids) >= self.max_output_tokens:
                raise ProtocolError("assistant turn exceeded its output token limit")
            seed = self._task_seed(
                task_index, stage, proposal, len(result.turns), len(result.partial.segment_seeds)
            )
            sample = await self.sampler.sample(
                trajectory_messages(root_messages, result.turns),
                self.tool_schemas,
                seed=seed,
                partial_token_ids=result.partial.token_ids,
                max_new_tokens=horizon - result.token_count,
            )
            result.partial.append(sample, seed)
            stats["model_requests"] += sample.model_requests
            stats["prompt_tokens"] += sample.prompt_tokens
            stats["generation_tokens"] += sample.generation_tokens
            stats["proposal_seconds"] += sample.proposal_seconds
            stats["scoring_seconds"] += sample.scoring_seconds
            stats["cached_prompt_tokens"] += sample.cached_prompt_tokens
            stats["scoring_cached_prompt_tokens"] += sample.scoring_cached_prompt_tokens
            if sample.stopped:
                turn = self._completed_turn(result.partial, world, len(result.turns))
                result.turns.append(turn)
                result.partial = PartialResponse()
                world = clone_world(turn.world_after)
        return result, stats

    async def run_task(
        self,
        row: dict[str, Any],
        *,
        task_index: int,
        trace_path: Any,
        event_path: Any,
    ) -> dict[str, Any]:
        started = time.monotonic()
        started_at = datetime.now(timezone.utc).isoformat()
        info = row.get("info", {})
        if isinstance(info, str):
            info = json.loads(info)
        info = copy.deepcopy(info)
        task_name = str(info.get("task_name") or row.get("task") or row.get("example_id"))
        root_messages = self._root_messages(row)
        root_world, initial_state, info = self._new_world(info)
        current = TokenTrajectory()
        stages: list[dict[str, Any]] = []
        proposals: list[dict[str, Any]] = []
        total_stats: dict[str, int | float] = {
            "model_requests": 0,
            "prompt_tokens": 0,
            "generation_tokens": 0,
            "proposal_seconds": 0.0,
            "scoring_seconds": 0.0,
            "cached_prompt_tokens": 0,
            "scoring_cached_prompt_tokens": 0,
        }
        rng = random.Random(self._task_seed(task_index, 0, 0, 0, 0))
        proposal_id = 0
        try:
            stage = 0
            while self.block_count is None or stage < self.block_count:
                if current.terminal or len(current.turns) >= self.max_steps:
                    break
                stage += 1
                horizon = stage * self.block_size
                stage_started = time.monotonic()
                current, stats = await self._extend(
                    current,
                    root_messages=root_messages,
                    root_world=root_world,
                    horizon=horizon,
                    task_index=task_index,
                    stage=stage,
                    proposal=0,
                )
                for key, value in stats.items():
                    total_stats[key] += value
                accepted_count = 0
                attempted_count = 0
                for mcmc_index in range(self.mcmc_steps):
                    if current.token_count == 0:
                        break
                    attempted_count += 1
                    proposal_id += 1
                    cut, forward_cut_probability = self._draw_cut(rng, current.token_count)
                    prefix = current.cut(cut)
                    checkpoint = prefix.turns[-1].world_after if prefix.turns else root_world
                    try:
                        proposed, proposal_stats = await self._extend(
                            prefix,
                            root_messages=root_messages,
                            root_world=root_world,
                            horizon=horizon,
                            task_index=task_index,
                            stage=stage,
                            proposal=proposal_id,
                        )
                    except ProtocolError as error:
                        record = {
                            "event": "proposal", "stage": stage, "horizon_tokens": horizon,
                            "proposal": proposal_id, "mcmc_index": mcmc_index,
                            "cut_token": cut, "cut_completed_turns": len(prefix.turns),
                            "cut_within_turn_tokens": len(prefix.partial.token_ids),
                            "checkpoint_sha256": world_fingerprint(checkpoint),
                            "accepted": False, "rejected_reason": str(error),
                        }
                        proposals.append(record)
                        self._emit(event_path, record)
                        continue
                    for key, value in proposal_stats.items():
                        total_stats[key] += value
                    reverse_cut_probability = token_cut_probability(
                        cut, proposed.token_count,
                        self.exact_cut_window, self.exact_global_cut_probability,
                    )
                    ratio = token_log_acceptance_ratio(
                        current, proposed, self.alpha,
                        forward_cut_probability=forward_cut_probability,
                        reverse_cut_probability=reverse_cut_probability,
                    )
                    log_uniform = math.log(max(rng.random(), 1e-300))
                    accepted = proposed.token_count > cut and log_uniform < min(0.0, ratio)
                    record = {
                        "event": "proposal", "stage": stage, "horizon_tokens": horizon,
                        "proposal": proposal_id, "mcmc_index": mcmc_index,
                        "cut_token": cut, "cut_completed_turns": len(prefix.turns),
                        "forward_cut_probability": forward_cut_probability,
                        "reverse_cut_probability": reverse_cut_probability,
                        "cut_within_turn_tokens": len(prefix.partial.token_ids),
                        "checkpoint_sha256": world_fingerprint(checkpoint),
                        "current_tokens": current.token_count,
                        "proposed_tokens": proposed.token_count,
                        "current_base_score": current.base_score,
                        "proposed_base_score": proposed.base_score,
                        "current_proposal_score": current.proposal_score,
                        "proposed_proposal_score": proposed.proposal_score,
                        "log_acceptance_ratio": ratio,
                        "log_uniform": log_uniform,
                        "accepted": accepted,
                        "proposed_turns": len(proposed.turns),
                        "proposed_partial_tokens": len(proposed.partial.token_ids),
                    }
                    proposals.append(record)
                    self._emit(event_path, record)
                    if accepted:
                        current = proposed
                        accepted_count += 1
                stage_record = {
                    "event": "stage", "stage": stage, "horizon_tokens": horizon,
                    "trajectory_tokens": current.token_count,
                    "trajectory_turns": len(current.turns),
                    "partial_tokens": len(current.partial.token_ids),
                    "terminal": current.terminal,
                    "mcmc_attempts": attempted_count,
                    "mcmc_acceptances": accepted_count,
                    "base_logprob": current.base_score,
                    "proposal_logprob": current.proposal_score,
                    "duration_seconds": time.monotonic() - stage_started,
                }
                stages.append(stage_record)
                self._emit(event_path, stage_record)
                if current.terminal:
                    break

            termination_reason = (
                "natural_terminal" if current.terminal else
                "max_steps" if len(current.turns) >= self.max_steps else
                "block_limit"
            )
            final_world = clone_world(current.turns[-1].world_after if current.turns else root_world)
            score_state = {"info": info, "initial_state": initial_state, "world": final_world}
            reward = float(self.partial_credit(score_state))
            passed = bool(self.task_completed_correctly(score_state))
            assertions = score_state.get("_assertion_results", [])
            scored_assertions = [item for item in assertions if not item.get("excluded", False)]
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace = {
                "task_name": task_name,
                "sampling": {
                    "algorithm": "exact_token_trajectory_power_mh",
                    "block_unit": "agent_generated_token",
                    "block_size": self.block_size,
                    "block_count": self.block_count,
                    "mcmc_steps": self.mcmc_steps,
                    "alpha": self.alpha,
                    "target": "p(agent_generated_tokens | exact_environment_prefix)^alpha",
                    "proposal": "q_T(agent_generated_tokens | exact_environment_prefix)",
                    "environment_restore": "deepcopy_worldstate_checkpoint",
                    "replay_previous_actions": False,
                    "tool_result_tokens_scored": False,
                    "exact_cut_window": self.exact_cut_window,
                    "exact_global_cut_probability": self.exact_global_cut_probability,
                },
                "root_messages": root_messages,
                "termination_reason": termination_reason,
                "selected_turns": [turn.trace_record() for turn in current.turns],
                "selected_partial": current.partial.trace_record(self.sampler.decode),
                "stages": stages,
                "proposals": proposals,
                "final_world_sha256": world_fingerprint(final_world),
                "final_world": final_world.model_dump(mode="json") if hasattr(final_world, "model_dump") else str(final_world),
            }
            trace_path.write_text(json.dumps(trace, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
            return {
                "id": int(row.get("_dataset_index", task_index)) + 1,
                "example_id": row.get("example_id"),
                "name": task_name,
                "score": reward,
                "passed": passed,
                "assertions_total": len(scored_assertions),
                "assertions_passed": sum(bool(item.get("passed")) for item in scored_assertions),
                "status": "success",
                "steps": len(current.turns),
                "generated_tokens_in_selected_trajectory": current.token_count,
                "num_model_calls": int(total_stats["model_requests"]),
                "num_tool_calls": sum(len(turn.tool_calls) for turn in current.turns),
                "input_tokens": int(total_stats["prompt_tokens"]),
                "output_tokens": int(total_stats["generation_tokens"]),
                "proposal_seconds": round(float(total_stats["proposal_seconds"]), 3),
                "base_scoring_seconds": round(float(total_stats["scoring_seconds"]), 3),
                "cached_prompt_tokens": int(total_stats["cached_prompt_tokens"]),
                "scoring_cached_prompt_tokens": int(total_stats["scoring_cached_prompt_tokens"]),
                "duration_seconds": round(time.monotonic() - started, 3),
                "sampling_stages": len(stages),
                "mcmc_attempts": sum(int(item["mcmc_attempts"]) for item in stages),
                "mcmc_acceptances": sum(int(item["mcmc_acceptances"]) for item in stages),
                "trajectory_terminal": current.terminal,
                "termination_reason": termination_reason,
                "trajectory_file": str(trace_path),
                "started_at": started_at,
                "finished_at": datetime.now(timezone.utc).isoformat(),
            }
        except Exception as error:
            return {
                "id": int(row.get("_dataset_index", task_index)) + 1,
                "example_id": row.get("example_id"),
                "name": task_name,
                "score": 0.0,
                "passed": False,
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
                "duration_seconds": round(time.monotonic() - started, 3),
                "trajectory_file": None,
                "started_at": started_at,
                "finished_at": datetime.now(timezone.utc).isoformat(),
            }
