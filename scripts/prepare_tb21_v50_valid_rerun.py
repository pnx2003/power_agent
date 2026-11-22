"""Build a clean sampling-2 cohort and identify trials that require rerunning."""

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "jobs/exact-token-trajectory-v45-valid-merged-42-20260920"
DESTINATION = ROOT / "jobs/exact-token-trajectory-v50-valid-merged-20260921"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def sampler_error(result: dict) -> dict | None:
    metadata = ((result.get("agent_result") or {}).get("metadata") or {})
    return (metadata.get("cumulative_mcmc_power") or {}).get("sampler_error")


def invalid_reason(result: dict) -> dict | None:
    exception = result.get("exception_info")
    if exception:
        return {
            "kind": "trial_exception",
            "exception_type": exception.get("exception_type"),
            "message": exception.get("exception_message"),
        }
    error = sampler_error(result)
    if error:
        return {"kind": "sampler_error", **error}
    reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    if reward not in {0, 1, 0.0, 1.0}:
        return {"kind": "missing_binary_reward", "reward": reward}
    return None


def hardlink_or_copy(source: str, destination: str) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main() -> None:
    if DESTINATION.exists():
        raise RuntimeError(f"Destination already exists: {DESTINATION}")
    DESTINATION.mkdir(parents=True)

    retained = []
    rerun = []
    seen = set()
    for result_path in sorted(SOURCE.glob("*/result.json")):
        result = read_json(result_path)
        task = result_path.parent.name.split("__", 1)[0]
        if task in seen:
            raise RuntimeError(f"Duplicate task in source cohort: {task}")
        seen.add(task)
        reason = invalid_reason(result)
        reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        if reason:
            rerun.append({
                "task": task,
                "reason": reason,
                "source_trial": str(result_path.parent),
            })
            continue

        destination = DESTINATION / result_path.parent.name
        shutil.copytree(
            result_path.parent,
            destination,
            symlinks=True,
            copy_function=hardlink_or_copy,
        )
        retained.append({
            "task": task,
            "reward": reward,
            "source_trial": str(result_path.parent),
            "merged_trial": str(destination),
        })

    if len(seen) != 89:
        raise RuntimeError(f"Expected 89 source tasks, found {len(seen)}")
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(SOURCE),
        "selection_rule": (
            "Retain exactly one finished trial per task with a binary verifier reward, "
            "no top-level exception_info, and no cumulative_mcmc_power.sampler_error."
        ),
        "counts": {
            "planned": len(seen),
            "retained": len(retained),
            "rerun": len(rerun),
            "retained_success": sum(row["reward"] == 1 for row in retained),
            "retained_failure": sum(row["reward"] == 0 for row in retained),
        },
        "retained_results": retained,
        "rerun_tasks": rerun,
    }
    (DESTINATION / "MERGE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(manifest["counts"]))


if __name__ == "__main__":
    main()
