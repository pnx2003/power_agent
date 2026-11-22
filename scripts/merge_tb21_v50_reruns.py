"""Merge completed, infrastructure-valid v50 reruns into the clean cohort."""

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from scripts.prepare_tb21_v50_valid_rerun import invalid_reason


ROOT = Path(__file__).resolve().parents[1]
MERGED = ROOT / "jobs/exact-token-trajectory-v50-valid-merged-20260921"
SOURCES = (
    ROOT / "jobs/exact-token-trajectory-v50-invalid-rerun-local-20260921",
    ROOT / "jobs/exact-token-trajectory-v50-invalid-rerun-remote-147-20260921",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def hardlink_or_copy(source: str, destination: str) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main() -> None:
    manifest_path = MERGED / "MERGE_MANIFEST.json"
    manifest = read_json(manifest_path)
    expected = {row["task"] for row in manifest["rerun_tasks"]}
    existing = {row["task"] for row in manifest["retained_results"]}
    valid: dict[str, tuple[float, Path]] = {}
    invalid = []

    for source in SOURCES:
        if not source.is_dir():
            raise RuntimeError(f"Missing rerun source: {source}")
        for result_path in sorted(source.glob("*/result.json")):
            result = read_json(result_path)
            if not result.get("finished_at"):
                continue
            task = result_path.parent.name.split("__", 1)[0]
            reason = invalid_reason(result)
            if reason:
                invalid.append({
                    "task": task,
                    "reason": reason,
                    "source_trial": str(result_path.parent),
                })
                continue
            reward = result["verifier_result"]["rewards"]["reward"]
            if task in valid:
                raise RuntimeError(f"Duplicate valid rerun result for {task}")
            valid[task] = (reward, result_path.parent)

    unexpected = set(valid) - expected
    if unexpected:
        raise RuntimeError(f"Unexpected v50 rerun tasks: {sorted(unexpected)}")
    overlap = set(valid) & existing
    if overlap:
        raise RuntimeError(f"v50 reruns overlap retained tasks: {sorted(overlap)}")

    for task, (reward, source_trial) in sorted(valid.items()):
        destination = MERGED / source_trial.name
        shutil.copytree(
            source_trial,
            destination,
            symlinks=True,
            copy_function=hardlink_or_copy,
        )
        manifest["retained_results"].append({
            "task": task,
            "reward": reward,
            "source_trial": str(source_trial),
            "merged_trial": str(destination),
            "cohort": "v50_infrastructure_rerun",
        })

    added = set(valid)
    manifest["rerun_tasks"] = [
        row for row in manifest["rerun_tasks"] if row["task"] not in added
    ]
    rows = manifest["retained_results"]
    manifest["counts"] = {
        "planned": 89,
        "retained": len(rows),
        "rerun": len(manifest["rerun_tasks"]),
        "retained_success": sum(row["reward"] == 1 for row in rows),
        "retained_failure": sum(row["reward"] == 0 for row in rows),
    }
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    manifest["v50_rerun_sources"] = [str(path) for path in SOURCES]
    manifest["v50_invalid_rerun_results"] = invalid
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "added": sorted(added),
        "invalid": invalid,
        "counts": manifest["counts"],
    }))


if __name__ == "__main__":
    main()
