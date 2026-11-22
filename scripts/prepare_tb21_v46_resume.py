"""Freeze valid v45 results before rerunning live-process-affected trials."""

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from scripts.run_tb21_v46_live_resume_shard import AFFECTED_TASKS


ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    ROOT / "jobs/exact-token-trajectory-v45-terminal-mh-local-gpu03-20260920",
    ROOT / "jobs/exact-token-trajectory-v45-terminal-mh-local-gpu47-20260920",
    ROOT / "jobs/exact-token-trajectory-v45-terminal-mh-remote-146-20260920-r1",
    ROOT / "jobs/exact-token-trajectory-v45-terminal-mh-remote-159-20260920-r2",
]
DESTINATION = ROOT / "jobs/exact-token-trajectory-v45-valid-merged-42-20260920"


def read_json(path: Path):
    return json.loads(path.read_text())


def hardlink_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main() -> None:
    if DESTINATION.exists():
        raise FileExistsError(DESTINATION)
    planned = {}
    trials = {}
    for source in SOURCES:
        config = read_json(source / "config.json")
        for task in config["datasets"][0]["task_names"]:
            if task in planned:
                raise RuntimeError(f"duplicate planned task: {task}")
            planned[task] = source
        for result_path in source.glob("*/result.json"):
            result = read_json(result_path)
            if not result.get("finished_at"):
                continue
            task = result_path.parent.name.split("__")[0]
            trials[task] = result_path.parent

    affected = set(AFFECTED_TASKS)
    retained = sorted(set(planned) - affected)
    if len(planned) != 89 or len(affected) != 47 or len(retained) != 42:
        raise RuntimeError("unexpected v45 cohort cardinality")
    missing = [task for task in retained if task not in trials]
    if missing:
        raise RuntimeError(f"retained tasks lack completed results: {missing}")

    DESTINATION.mkdir(parents=True)
    rows = []
    for task in retained:
        source_trial = trials[task]
        destination_trial = DESTINATION / source_trial.name
        shutil.copytree(
            source_trial, destination_trial, symlinks=True,
            copy_function=hardlink_or_copy,
        )
        result = read_json(destination_trial / "result.json")
        reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        exception = (result.get("exception_info") or {}).get("exception_type")
        rows.append({
            "task": task,
            "reward": reward,
            "exception": exception,
            "source_trial": str(source_trial),
            "merged_trial": str(destination_trial),
        })

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_rule": (
            "Retain every completed v45 task not selected before rerun by the "
            "live-process-blocking rule; never select by the rerun reward."
        ),
        "affected_rule": (
            "Unfinished trial, unscored trial, or non-passing completed trial with "
            "a restorable_turn_wait_started event."
        ),
        "source_jobs": [str(path) for path in SOURCES],
        "counts": {
            "planned": len(planned),
            "retained": len(retained),
            "rerun": len(affected),
            "retained_success": sum(row["reward"] == 1 for row in rows),
            "retained_failure": sum(row["reward"] == 0 for row in rows),
        },
        "rerun_tasks": AFFECTED_TASKS,
        "retained_results": rows,
    }
    (DESTINATION / "MERGE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
