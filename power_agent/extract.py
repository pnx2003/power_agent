"""Extract Harbor trials into a stable, analysis-ready trajectory schema."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


def _nested(data: dict[str, Any], *keys: str, default: Any = None) -> Any:
    current: Any = data
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _seconds(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    try:
        return (
            datetime.fromisoformat(end.replace("Z", "+00:00"))
            - datetime.fromisoformat(start.replace("Z", "+00:00"))
        ).total_seconds()
    except ValueError:
        return None


def _finite_numbers(values: Any) -> list[float] | None:
    if not isinstance(values, list):
        return None
    result: list[float] = []
    for value in values:
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        result.append(number)
    return result


@dataclass(frozen=True)
class TrajectoryRecord:
    trajectory_id: str
    task_name: str
    attempt: str
    seed: int | None
    reward: float | None
    status: str
    invalid_reason: str | None
    num_turns: int
    total_completion_tokens: int
    total_logprob: float | None
    mean_token_logprob: float | None
    turn_score_sum: float | None
    turn_score_mean: float | None
    per_turn_token_counts: list[int]
    per_turn_logprob_sum: list[float]
    per_turn_mean_logprob: list[float | None]
    prefix_turn_logprob: list[float]
    prefix_turn_normalized_score: list[float]
    prompt_token_ids: list[list[int]] | None
    completion_token_ids: list[list[int]] | None
    logprobs: list[list[float]]
    assistant_responses: list[str]
    reasoning_content: list[str]
    commands: list[str]
    observations: list[str]
    command_alignment_available: bool
    command_token_count: int | None
    command_logprob_sum: float | None
    command_mean_logprob: float | None
    wall_time: float | None
    agent_wall_time: float | None
    input_tokens: int | None
    output_tokens: int | None
    model_id: str | None
    temperature: float | None
    api_base: str | None
    harbor_version: str | None
    source_trial_dir: str
    trajectory_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rollout_arrays(result: dict[str, Any]) -> tuple[Any, Any, Any]:
    details = _nested(result, "agent_result", "rollout_details", default=[]) or []
    prompt_ids: list[Any] = []
    completion_ids: list[Any] = []
    logprobs: list[Any] = []
    for detail in details:
        if not isinstance(detail, dict):
            continue
        prompt_ids.extend(detail.get("prompt_token_ids") or [])
        completion_ids.extend(detail.get("completion_token_ids") or [])
        logprobs.extend(detail.get("logprobs") or [])
    return prompt_ids or None, completion_ids or None, logprobs or None


def extract_trial(trial_dir: str | Path, harbor_version: str | None = None) -> TrajectoryRecord:
    trial_path = Path(trial_dir)
    result = json.loads((trial_path / "result.json").read_text(encoding="utf-8"))
    trajectory_path = trial_path / "agent" / "trajectory.json"
    trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
    agent_steps = [step for step in trajectory.get("steps", []) if step.get("source") == "agent"]
    rollout_prompt_ids, rollout_completion_ids, rollout_logprobs = _rollout_arrays(result)

    prompts: list[list[int]] = []
    completions: list[list[int]] = []
    all_logprobs: list[list[float]] = []
    assistant_responses: list[str] = []
    reasoning: list[str] = []
    commands: list[str] = []
    observations: list[str] = []
    invalid_reasons: list[str] = []

    for index, step in enumerate(agent_steps):
        metrics = step.get("metrics") or {}
        values = metrics.get("logprobs")
        if values is None and rollout_logprobs and index < len(rollout_logprobs):
            values = rollout_logprobs[index]
        finite = _finite_numbers(values)
        if not finite:
            invalid_reasons.append(f"turn {index + 1}: missing/empty/non-finite logprobs")
            finite = []
        all_logprobs.append(finite)

        prompt_ids = metrics.get("prompt_token_ids")
        if prompt_ids is None and rollout_prompt_ids and index < len(rollout_prompt_ids):
            prompt_ids = rollout_prompt_ids[index]
        if isinstance(prompt_ids, list) and all(isinstance(item, int) for item in prompt_ids):
            prompts.append(prompt_ids)

        completion_ids = metrics.get("completion_token_ids")
        if (
            completion_ids is None
            and rollout_completion_ids
            and index < len(rollout_completion_ids)
        ):
            completion_ids = rollout_completion_ids[index]
        if isinstance(completion_ids, list) and all(
            isinstance(item, int) for item in completion_ids
        ):
            completions.append(completion_ids)
            if finite and len(completion_ids) != len(finite):
                invalid_reasons.append(
                    f"turn {index + 1}: completion IDs/logprobs misaligned "
                    f"({len(completion_ids)} != {len(finite)})"
                )
        completion_count = metrics.get("completion_tokens")
        if isinstance(completion_count, int) and finite and completion_count != len(finite):
            invalid_reasons.append(
                f"turn {index + 1}: completion token count/logprobs misaligned "
                f"({completion_count} != {len(finite)})"
            )

        assistant_responses.append(str(step.get("message") or ""))
        reasoning.append(str(step.get("reasoning_content") or ""))
        for call in step.get("tool_calls") or []:
            arguments = call.get("arguments") or {}
            if isinstance(arguments, dict) and "keystrokes" in arguments:
                commands.append(str(arguments["keystrokes"]))
        observation = step.get("observation") or {}
        for item in observation.get("results") or []:
            if isinstance(item, dict) and item.get("content") is not None:
                observations.append(str(item["content"]))

    token_counts = [len(values) for values in all_logprobs]
    turn_sums = [math.fsum(values) for values in all_logprobs]
    turn_means = [
        total / count
        for total, count in zip(turn_sums, token_counts, strict=True)
        if count
    ]
    prefix_full: list[float] = []
    prefix_turn: list[float] = []
    running_full = 0.0
    running_turn = 0.0
    for total, count in zip(turn_sums, token_counts, strict=True):
        running_full += total
        prefix_full.append(running_full)
        if count:
            running_turn += total / count
        prefix_turn.append(running_turn)

    total_tokens = sum(token_counts)
    total_logprob = math.fsum(turn_sums) if total_tokens and not invalid_reasons else None
    reward_raw = _nested(result, "verifier_result", "rewards", "reward")
    reward = float(reward_raw) if isinstance(reward_raw, int | float) else None
    task_name = str(result.get("task_name") or trial_path.name).removeprefix("terminal-bench/")
    config = result.get("config") or {}
    agent_config = config.get("agent") or {}
    agent_kwargs = agent_config.get("kwargs") or {}
    trajectory_bytes = trajectory_path.read_bytes()
    status = "error" if result.get("exception_info") else "complete"
    if invalid_reasons and status != "error":
        status = "invalid"

    return TrajectoryRecord(
        trajectory_id=str(result.get("id") or trial_path.name),
        task_name=task_name,
        attempt=str(result.get("trial_name") or trial_path.name),
        seed=agent_kwargs.get("seed") if isinstance(agent_kwargs.get("seed"), int) else None,
        reward=reward,
        status=status,
        invalid_reason="; ".join(invalid_reasons) or None,
        num_turns=len(agent_steps),
        total_completion_tokens=total_tokens,
        total_logprob=total_logprob,
        mean_token_logprob=(total_logprob / total_tokens if total_logprob is not None else None),
        turn_score_sum=(math.fsum(turn_means) if total_logprob is not None else None),
        turn_score_mean=(
            math.fsum(turn_means) / len(turn_means)
            if turn_means and total_logprob is not None
            else None
        ),
        per_turn_token_counts=token_counts,
        per_turn_logprob_sum=turn_sums,
        per_turn_mean_logprob=[
            total / count if count else None
            for total, count in zip(turn_sums, token_counts, strict=True)
        ],
        prefix_turn_logprob=prefix_full,
        prefix_turn_normalized_score=prefix_turn,
        prompt_token_ids=prompts if len(prompts) == len(agent_steps) else None,
        completion_token_ids=completions if len(completions) == len(agent_steps) else None,
        logprobs=all_logprobs,
        assistant_responses=assistant_responses,
        reasoning_content=reasoning,
        commands=commands,
        observations=observations,
        command_alignment_available=False,
        command_token_count=None,
        command_logprob_sum=None,
        command_mean_logprob=None,
        wall_time=_seconds(result.get("started_at"), result.get("finished_at")),
        agent_wall_time=_seconds(
            _nested(result, "agent_execution", "started_at"),
            _nested(result, "agent_execution", "finished_at"),
        ),
        input_tokens=_nested(result, "agent_result", "n_input_tokens"),
        output_tokens=_nested(result, "agent_result", "n_output_tokens"),
        model_id=_nested(result, "agent_info", "model_info", "name")
        or agent_config.get("model_name"),
        temperature=agent_kwargs.get("temperature"),
        api_base=agent_kwargs.get("api_base"),
        harbor_version=harbor_version,
        source_trial_dir=str(trial_path.resolve()),
        trajectory_hash="sha256:" + hashlib.sha256(trajectory_bytes).hexdigest(),
    )


def extract_job(job_dir: str | Path, harbor_version: str | None = None) -> list[TrajectoryRecord]:
    job_path = Path(job_dir)
    records: list[TrajectoryRecord] = []
    for result_path in sorted(job_path.glob("*/result.json")):
        trajectory_path = result_path.parent / "agent" / "trajectory.json"
        if not trajectory_path.exists():
            continue
        records.append(extract_trial(result_path.parent, harbor_version=harbor_version))
    return records


def write_jsonl(records: list[TrajectoryRecord], output: str | Path) -> None:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), sort_keys=True, allow_nan=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
