"""Run the predeclared Agent power comparisons through Harbor's real verifier."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from harbor.models.trial.config import TrialConfig
from harbor.trial.trial import Trial


def choose_retry(scores):
    available = [index for index, score in enumerate(scores) if score is not None]
    return max(available, key=lambda index: scores[index]) if available else 0


def expand_cases(config):
    case_index = 0
    for regime in config["regimes"]:
        for task in config["tasks"]:
            for seed in config["seeds"]:
                methods = config["methods"]
                if config.get("method_order") == "rotate_by_case":
                    offset = case_index % len(methods)
                    methods = methods[offset:] + methods[:offset]
                for method in methods:
                    yield regime, task, seed, method
                case_index += 1


def make_trial_config(config, job_dir, regime, task, seed, method, attempt):
    attempts = method["attempts"]
    kwargs = dict(config["agent_common"], **method["kwargs"])
    kwargs.update(
        sampling_seed=seed + attempt * 1000000,
        max_total_tokens=regime["max_total_tokens"] // attempts,
        sampling_budget_sec=regime["sampling_budget_sec"] / attempts,
        budget_scope=regime["budget_scope"],
    )
    return TrialConfig.model_validate(dict(
        task={"path": str(Path(config["task_root"]) / task)},
        trial_name=f'{regime["name"]}--{task}--{seed}--{method["name"]}--{attempt + 1}',
        trials_dir=str(job_dir),
        environment_build_timeout_multiplier=10,
        agent={
            "import_path": method["import_path"],
            "model_name": config["model_name"],
            "override_timeout_sec": config["agent_timeout_sec"],
            "kwargs": kwargs,
        },
        environment=config["environment"],
        verifier={"override_timeout_sec": config["verifier_timeout_sec"]},
        artifacts=["/app"],
    ))


def phase_seconds(result, phase):
    timing = result.get(phase)
    if not timing or not timing.get("started_at") or not timing.get("finished_at"):
        return None
    return (
        datetime.fromisoformat(timing["finished_at"])
        - datetime.fromisoformat(timing["started_at"])
    ).total_seconds()


def trial_measurements(trial_dir, result, elapsed, creation_error):
    agent_result = result.get("agent_result") or {}
    details = (agent_result.get("metadata") or {}).get("agent_power_research", {})
    events_path = trial_dir / "agent" / "research_events.jsonl"
    events = []
    if events_path.exists():
        with events_path.open() as stream:
            events = [json.loads(line) for line in stream]
    if not details:
        finished = [event for event in events if event["event"] == "finished"]
        details = finished[-1] if finished else {}
    timings = {}
    for event_name in ("tool_execution", "checkpoint_save_timing", "checkpoint_load_timing"):
        matching = [event for event in events if event["event"] == event_name]
        timings[event_name + "_seconds"] = math.fsum(event["seconds"] for event in matching)
        timings[event_name + "_count"] = len(matching)
    samples = [event for event in events if event["event"] == "sample"]
    selections = [event for event in events if event["event"] == "selection"]
    verifier = result.get("verifier_result") or {}
    return dict(
        trial_path=str(trial_dir),
        rewards=verifier.get("rewards"),
        exception=result.get("exception_info") or creation_error,
        retry_score=details.get("selected_mean_base_score"),
        research=details,
        output_tokens=details.get("output_tokens", agent_result.get("n_output_tokens")),
        input_tokens=details.get("input_tokens", agent_result.get("n_input_tokens")),
        unmeasured_generation_calls=details.get("unmeasured_generation_calls"),
        trial_wall_seconds=elapsed,
        environment_setup_seconds=phase_seconds(result, "environment_setup"),
        agent_setup_seconds=phase_seconds(result, "agent_setup"),
        agent_execution_seconds=phase_seconds(result, "agent_execution"),
        verifier_seconds=phase_seconds(result, "verifier"),
        sample_count=len(samples),
        selection_count=len(selections),
        actual_candidate_counts=[event["actual_candidates"] for event in selections],
        selection_ess=[event["ess"] for event in selections],
        **timings,
    )


async def run_comparison(config, job_dir):
    for regime, task, seed, method in expand_cases(config):
        attempts = []
        for attempt in range(method["attempts"]):
            trial_config = make_trial_config(config, job_dir, regime, task, seed, method, attempt)
            trial_dir = job_dir / trial_config.trial_name
            started = time.monotonic()
            print(json.dumps({"event": "trial_start", "trial": str(trial_dir),
                              "utc": datetime.now(timezone.utc).isoformat()}), flush=True)
            result = {}
            creation_error = None
            try:
                trial = await Trial.create(trial_config)
                result = (await trial.run()).model_dump(mode="json")
            except Exception as error:
                creation_error = {"exception_type": type(error).__name__,
                                  "exception_message": str(error)}
                if (trial_dir / "result.json").exists():
                    result = json.loads((trial_dir / "result.json").read_text())
            measurements = trial_measurements(
                trial_dir, result, time.monotonic() - started, creation_error
            )
            attempts.append(measurements)
            with (job_dir / "attempt_results.jsonl").open("a") as stream:
                stream.write(json.dumps(measurements) + "\n")
            print(json.dumps({"event": "trial_end", **measurements}), flush=True)
        selected = choose_retry([attempt["retry_score"] for attempt in attempts])
        totals = {}
        for key in (
            "output_tokens", "input_tokens", "unmeasured_generation_calls",
            "trial_wall_seconds", "environment_setup_seconds", "agent_setup_seconds",
            "agent_execution_seconds", "verifier_seconds", "tool_execution_seconds",
            "checkpoint_save_timing_seconds", "checkpoint_load_timing_seconds",
        ):
            values = [attempt[key] for attempt in attempts]
            totals[key] = sum(value for value in values if value is not None)
            totals[key + "_missing_attempts"] = sum(value is None for value in values)
        row = dict(
            regime=regime, task=task, seed=seed, method=method["name"],
            attempts=attempts, selected_attempt=selected + 1,
            selected_trial_path=attempts[selected]["trial_path"],
            selected_rewards=attempts[selected]["rewards"],
            selected_exception=attempts[selected]["exception"],
            selection_rule="maximum_selected_trajectory_mean_native_logp_tie_first",
            hidden_verifier_used_for_selection=False,
            totals=totals,
        )
        with (job_dir / "case_results.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps({"event": "case_end", "method": method["name"],
                          "task": task, "seed": seed, "selected_attempt": selected + 1,
                          "selected_rewards": row["selected_rewards"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    job_dir = Path("jobs") / config["job_name"]
    if not config["job_name"].startswith("agent-power-research-"):
        raise ValueError("Use the mission-owned job prefix")
    cases = list(expand_cases(config))
    for regime, task, seed, method in cases:
        if not (Path(config["task_root"]) / task / "task.toml").is_file():
            raise ValueError(f"Missing local benchmark task: {task}")
        for attempt in range(method["attempts"]):
            make_trial_config(config, job_dir, regime, task, seed, method, attempt)
    print(json.dumps({"event": "configuration_valid", "cases": len(cases),
                      "trials": sum(method["attempts"] for _, _, _, method in cases),
                      "job_dir": str(job_dir)}), flush=True)
    if args.validate_only:
        return
    load_dotenv("/cpfs01/pnx/terminal-bench-2-1/pnx/.env")
    job_dir.mkdir(parents=True, exist_ok=False)
    (job_dir / "research_config.json").write_text(json.dumps(config, indent=2) + "\n")
    asyncio.run(run_comparison(config, job_dir))


if __name__ == "__main__":
    main()
