"""Freeze completed, unsuccessful v19 tasks that exercised repaired paths."""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    ROOT / "jobs/artifact-mcmc-power-v19-failed-20260910",
    ROOT / "jobs/artifact-mcmc-power-v19-remaining-20260910",
)
OUTPUT_CONFIG = ROOT / "configs/artifact_mcmc_v20_affected.json"
OUTPUT_MANIFEST = ROOT / "docs/v20_affected_manifest.json"
JOB_NAME = "artifact-mcmc-power-v20-affected-20260911"


def reward_from_result(result):
    rewards = (result.get("verifier_result") or {}).get("rewards") or {}
    if "reward" in rewards:
        return rewards["reward"]
    if rewards:
        return sum(rewards.values()) / len(rewards)
    return result.get("reward")


def audit_events(path):
    checkpoint_status = {}
    reasons = Counter()
    for line in path.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            reasons["malformed_event_log_line"] += 1
            continue
        event_type = event.get("event")
        sample_id = event.get("sample_id")
        if event_type == "checkpoint_saved":
            checkpoint_status[sample_id] = "saved"
        elif event_type == "checkpoint_deferred":
            checkpoint_status[sample_id] = "deferred"
        elif event_type == "generation_incomplete":
            reasons["incomplete_generation_observed"] += 1
        elif event_type == "sample":
            if "Previous response had parsing errors:" in event.get("observation", ""):
                reasons["parser_invalid_turn_recorded"] += 1
        elif event_type == "proposal":
            current_ids = event.get("current_sample_ids") or []
            if current_ids and checkpoint_status.get(current_ids[-1]) == "deferred":
                reasons["mh_started_with_unrestorable_incumbent_tail"] += 1
    return dict(reasons)


def main():
    rows = []
    for source in SOURCES:
        for trial in sorted(path for path in source.iterdir() if path.is_dir()):
            result_path = trial / "result.json"
            event_path = trial / "agent/cumulative_mcmc_events.jsonl"
            if not result_path.exists() or not event_path.exists():
                continue
            result = json.loads(result_path.read_text())
            reward = reward_from_result(result)
            if reward == 1:
                continue
            reasons = audit_events(event_path)
            repaired_reasons = {
                key: value for key, value in reasons.items()
                if key in {
                    "incomplete_generation_observed",
                    "parser_invalid_turn_recorded",
                    "mh_started_with_unrestorable_incumbent_tail",
                }
            }
            if not repaired_reasons:
                continue
            rows.append({
                "task": trial.name.split("__", 1)[0],
                "source_job": source.name,
                "source_trial": str(trial),
                "source_reward": reward,
                "source_exception": (result.get("exception_info") or {}).get("exception_type"),
                "reasons": repaired_reasons,
                "directly_exercises_new_v20_path": bool(
                    repaired_reasons.keys()
                    & {"parser_invalid_turn_recorded", "mh_started_with_unrestorable_incumbent_tail"}
                ),
            })

    task_names = [row["task"] for row in rows]
    if len(task_names) != len(set(task_names)):
        raise RuntimeError("A task was selected from more than one source job")
    if not task_names:
        raise RuntimeError("No completed affected tasks were found")

    config = json.loads((ROOT / "configs/artifact_mcmc_v19_failed.json").read_text())
    config["job_name"] = JOB_NAME
    config["agents"][0]["kwargs"]["api_base"] = "http://127.0.0.1:8000/v1"
    config["agents"][0]["kwargs"]["defer_mcmc_while_busy"] = True
    config["datasets"][0]["task_names"] = task_names

    reason_counts = Counter()
    for row in rows:
        reason_counts.update(row["reasons"])
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "job_name": JOB_NAME,
        "implementation_version": "2026.09.11.1",
        "source_jobs": [str(path) for path in SOURCES],
        "selection_rule": (
            "Completed non-success v19 trials with an incomplete generation, a parser-invalid "
            "turn recorded in trajectory state, or an MH proposal started while the incumbent "
            "tail lacked a restorable checkpoint. Unfinished and successful trials are excluded."
        ),
        "attribution_note": (
            "Incomplete generations were already discarded in v19; incomplete-only tasks are "
            "retests, not direct evidence for the parser/busy fixes."
        ),
        "task_count": len(rows),
        "direct_fix_task_count": sum(row["directly_exercises_new_v20_path"] for row in rows),
        "incomplete_only_task_count": sum(not row["directly_exercises_new_v20_path"] for row in rows),
        "reason_event_counts": dict(reason_counts),
        "tasks": rows,
    }

    for path, data in ((OUTPUT_CONFIG, config), (OUTPUT_MANIFEST, manifest)):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite frozen output: {path}")
        path.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({
        "job_name": JOB_NAME,
        "task_count": len(rows),
        "direct_fix_task_count": manifest["direct_fix_task_count"],
        "incomplete_only_task_count": manifest["incomplete_only_task_count"],
        "config": str(OUTPUT_CONFIG),
        "manifest": str(OUTPUT_MANIFEST),
    }, indent=2))


if __name__ == "__main__":
    main()
