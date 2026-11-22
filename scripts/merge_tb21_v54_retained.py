"""Materialize the retained v54 cohort and the two validated QEMU pilots."""

import json
import shutil
from pathlib import Path


ROOT = Path("/cpfs01/pnx/power_agent")
RESUME_MANIFEST = ROOT / "logs/tb21_v54_resume_manifest.json"
QEMU_JOB = ROOT / "jobs/exact-token-trajectory-v54-live-mh4-qemu-pilot-20260922"
DESTINATION = ROOT / "jobs/exact-token-trajectory-v54-live-mh4-retained-20260922"
QEMU_TASKS = {"qemu-alpine-ssh", "qemu-startup"}


def task_name(trial: Path) -> str:
    return trial.name.split("__", 1)[0]


def validated_trial(trial: Path) -> float:
    reward_path = trial / "verifier/reward.txt"
    result_path = trial / "result.json"
    if not trial.is_dir() or not reward_path.is_file() or not result_path.is_file():
        raise RuntimeError(f"Incomplete retained trial: {trial}")
    json.loads(result_path.read_text())
    reward = float(reward_path.read_text().strip())
    if reward not in {0.0, 1.0}:
        raise RuntimeError(f"Unexpected reward {reward} in {trial}")
    return reward


def main() -> None:
    if DESTINATION.exists():
        raise RuntimeError(f"Destination already exists: {DESTINATION}")

    resume_rows = json.loads(RESUME_MANIFEST.read_text())["tasks"]
    selected = []
    for row in resume_rows:
        if not row["rerun"]:
            selected.append((row["task"], Path(row["source"]), "v53_unaffected"))

    qemu_trials = sorted(QEMU_JOB.glob("*__*"))
    if {task_name(trial) for trial in qemu_trials} != QEMU_TASKS:
        raise RuntimeError("QEMU pilot does not contain exactly the two expected tasks")
    selected.extend((task_name(trial), trial, "v54_qemu_validated") for trial in qemu_trials)

    tasks = [task for task, _, _ in selected]
    if len(selected) != 22 or len(set(tasks)) != 22:
        raise RuntimeError(f"Expected 22 unique retained tasks, got {len(set(tasks))}")

    checked = []
    for task, source, cohort in selected:
        if task_name(source) != task:
            raise RuntimeError(f"Task/source mismatch: {task} vs {source}")
        reward = validated_trial(source)
        if cohort == "v54_qemu_validated" and reward != 1.0:
            raise RuntimeError(f"Validated QEMU task did not pass: {task}")
        checked.append((task, source, cohort, reward))

    DESTINATION.mkdir(parents=True)
    rows = []
    for task, source, cohort, reward in checked:
        destination = DESTINATION / source.name
        shutil.copytree(source, destination, symlinks=True)
        copied_reward = validated_trial(destination)
        if copied_reward != reward:
            raise RuntimeError(f"Reward changed while copying {task}")
        rows.append({
            "task": task,
            "trial": destination.name,
            "source": str(source),
            "cohort": cohort,
            "reward": reward,
        })

    summary = {
        "selection_rule": "20 unaffected v53 trials plus two independently graded v54 QEMU pilots",
        "task_count": len(rows),
        "successes": sum(row["reward"] == 1.0 for row in rows),
        "failures": sum(row["reward"] == 0.0 for row in rows),
        "results": rows,
    }
    (DESTINATION / "selection_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps({key: summary[key] for key in ("task_count", "successes", "failures")}))


if __name__ == "__main__":
    main()
