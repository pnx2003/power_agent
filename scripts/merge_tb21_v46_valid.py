"""Merge every infrastructure-valid frozen v46 result into the v45 cohort."""

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MERGED = ROOT / "jobs/exact-token-trajectory-v45-valid-merged-42-20260920"
SOURCES = sorted((ROOT / "jobs").glob("exact-token-trajectory-v46-live-resume-*"))


def read_json(path: Path):
    return json.loads(path.read_text())


def hardlink_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main() -> None:
    manifest_path = MERGED / "MERGE_MANIFEST.json"
    manifest = read_json(manifest_path)
    existing = {row["task"] for row in manifest["retained_results"]}
    additions = []
    for source in SOURCES:
        for result_path in source.glob("*/result.json"):
            result = read_json(result_path)
            if not result.get("finished_at"):
                continue
            task = result_path.parent.name.split("__")[0]
            exception = (result.get("exception_info") or {}).get("exception_type")
            reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
            # Freeze every normally completed result, independent of reward.
            if exception is not None or reward not in {0, 1, 0.0, 1.0}:
                continue
            if task in existing:
                raise RuntimeError(f"v46 valid result overlaps retained task: {task}")
            additions.append((task, reward, result_path.parent))

    if len(additions) != 3:
        raise RuntimeError(f"Expected three frozen valid v46 results, found {len(additions)}")
    for task, reward, source_trial in sorted(additions):
        destination = MERGED / source_trial.name
        shutil.copytree(
            source_trial, destination, symlinks=True,
            copy_function=hardlink_or_copy,
        )
        manifest["retained_results"].append({
            "task": task,
            "reward": reward,
            "exception": None,
            "source_trial": str(source_trial),
            "merged_trial": str(destination),
            "cohort": "v46_valid_before_preflight_refill",
        })
        existing.add(task)

    added_tasks = {item[0] for item in additions}
    manifest["rerun_tasks"] = [
        task for task in manifest["rerun_tasks"] if task not in added_tasks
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
    manifest["v46_valid_selection_rule"] = (
        "Freeze every normally scored v46 result completed before stopping the job; "
        "exclude all exceptions and never select according to reward."
    )
    manifest["source_jobs"].extend(
        str(path) for path in SOURCES if str(path) not in manifest["source_jobs"]
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "added": sorted(added_tasks),
        "counts": manifest["counts"],
    }, indent=2))


if __name__ == "__main__":
    main()
