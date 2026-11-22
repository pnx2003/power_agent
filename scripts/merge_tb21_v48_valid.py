"""Consolidate the completed local v48 refill into the frozen sampling-2 cohort."""

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MERGED = ROOT / "jobs/exact-token-trajectory-v45-valid-merged-42-20260920"
SOURCES = (
    ROOT / "jobs/exact-token-trajectory-v48-infra-refill-local-gpu03-20260920",
    ROOT / "jobs/exact-token-trajectory-v48-infra-refill-local-gpu47-20260920",
    ROOT / "jobs/exact-token-trajectory-v49-recovery-local-gpu03-20260921",
    ROOT / "jobs/exact-token-trajectory-v49-recovery-local-gpu47-20260921",
    ROOT / "jobs/exact-token-trajectory-v49-recovery-remote-147-20260921",
)
INFRA_EXCEPTIONS = {
    "AgentBayImagePreflightError",
    "AgentBayImagePullTimeout",
    "AgentBayTransportError",
    "ModelProviderError",
}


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
    expected = set(manifest["rerun_tasks"])
    existing = {row["task"] for row in manifest["retained_results"]}
    additions = []

    for source in SOURCES:
        if not source.is_dir():
            raise RuntimeError(f"Missing completed v48 source: {source}")
        for result_path in source.glob("*/result.json"):
            result = read_json(result_path)
            if not result.get("finished_at"):
                continue
            task = result_path.parent.name.split("__", 1)[0]
            exception = (result.get("exception_info") or {}).get("exception_type")
            reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
            if reward not in {0, 1, 0.0, 1.0}:
                # Interrupted v48 trial directories are retained for audit but
                # replaced by a scored v49 rerun of the same task.
                continue
            if exception in INFRA_EXCEPTIONS:
                raise RuntimeError(f"Infrastructure-invalid result: {task}: {exception}")
            additions.append((task, reward, exception, result_path.parent))

    tasks = [item[0] for item in additions]
    if len(tasks) != len(set(tasks)):
        raise RuntimeError("Duplicate scored task results found across refill shards")
    if set(tasks) != expected:
        raise RuntimeError(
            f"v48 cohort mismatch: missing={sorted(expected - set(tasks))} "
            f"extra={sorted(set(tasks) - expected)}"
        )
    if existing & set(tasks):
        raise RuntimeError(f"v48 overlaps retained tasks: {sorted(existing & set(tasks))}")

    for task, reward, exception, source_trial in sorted(additions):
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
            "exception": exception,
            "source_trial": str(source_trial),
            "merged_trial": str(destination),
            "cohort": "v48_v49_infrastructure_refill",
        })

    rows = manifest["retained_results"]
    manifest["rerun_tasks"] = []
    manifest["counts"] = {
        "planned": 89,
        "retained": len(rows),
        "rerun": 0,
        "retained_success": sum(row["reward"] == 1 for row in rows),
        "retained_failure": sum(row["reward"] == 0 for row in rows),
    }
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    manifest["v48_valid_selection_rule"] = (
        "Freeze all 44 predeclared refill tasks across the stopped local v48 "
        "shards and v49 recovery shards; require a binary verifier reward and "
        "reject infrastructure failures."
    )
    manifest["source_jobs"].extend(
        str(path) for path in SOURCES if str(path) not in manifest["source_jobs"]
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"added": len(additions), "counts": manifest["counts"]}))


if __name__ == "__main__":
    main()
