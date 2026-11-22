"""Collect completed, scored v57-v61 TB2.1 trials without touching live jobs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "jobs"
DESTINATION = ROOT / "exact-token-trajectory-v57-v61-valid-merged-20260924"
SOURCES = (
    "exact-token-trajectory-v61-disk-guard-interrupted-20260924",
    "exact-token-trajectory-v60-disk-guard-pending-20260924",
    "exact-token-trajectory-v59-disk-guard-two-20260924",
    "exact-token-trajectory-v58-mh4-local-tp8-refill-20260924",
    "exact-token-trajectory-v57-mh4-long-cache-local-20260922",
    "exact-token-trajectory-v57-mh4-long-cache-remote-147-20260922",
)


def valid_result(path: Path) -> tuple[str, float] | None:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    task = str(result.get("task_name") or "").rsplit("/", 1)[-1]
    if (
        result.get("exception_info") is not None
        or not task
        or isinstance(reward, bool)
        or not isinstance(reward, (int, float))
        or not math.isfinite(reward)
    ):
        return None
    return task, float(reward)


def main() -> None:
    DESTINATION.mkdir(exist_ok=True)
    provenance = DESTINATION / "source_job_metadata"
    provenance.mkdir(exist_ok=True)
    for source_name in SOURCES:
        source = ROOT / source_name
        for filename in ("config.json", "job.log"):
            original = source / filename
            retained = provenance / f"{source_name}.{filename}"
            if original.is_file() and not retained.exists():
                os.link(original, retained)
    manifest_path = DESTINATION / "selection_manifest.json"
    existing = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {"results": []}
    selected = {row["task"]: row for row in existing["results"]}

    for source_name in SOURCES:
        source = ROOT / source_name
        if not source.is_dir():
            continue
        for result_path in sorted(source.glob("*/result.json")):
            checked = valid_result(result_path)
            if checked is None:
                continue
            task, reward = checked
            if task in selected:
                continue
            trial = result_path.parent
            target = DESTINATION / trial.name
            if target.exists():
                raise RuntimeError(f"Trial collision: {target}")
            shutil.copytree(trial, target, copy_function=os.link, symlinks=True)
            if valid_result(target / "result.json") != checked:
                raise RuntimeError(f"Copied result changed: {task}")
            selected[task] = {
                "task": task,
                "trial": trial.name,
                "source_job": source_name,
                "source_result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
                "reward": reward,
            }

    rows = [selected[task] for task in sorted(selected)]
    summary = {
        "selection_rule": "first completed finite-score trial per task, preferring newer source jobs",
        "task_count": len(rows),
        "passed_count": sum(row["reward"] == 1.0 for row in rows),
        "results": rows,
    }
    temporary = manifest_path.with_name(f".{manifest_path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    print(json.dumps({key: summary[key] for key in ("task_count", "passed_count")}))


if __name__ == "__main__":
    main()
