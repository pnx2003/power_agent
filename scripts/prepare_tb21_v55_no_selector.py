"""Freeze selector-unaffected v54 results and schedule the remaining tasks."""

import json
import shutil
from pathlib import Path


ROOT = Path("/cpfs01/pnx/power_agent")
UNIVERSE_MANIFEST = ROOT / "logs/tb21_v54_resume_manifest.json"
MANIFEST = ROOT / "logs/tb21_v55_no_selector_manifest.json"
DESTINATION = ROOT / "jobs/exact-token-trajectory-v55-mh4-no-selector-retained-20260922"
SOURCES = (
    ROOT / "jobs/exact-token-trajectory-v54-live-mh4-retained-20260922",
    ROOT / "jobs/exact-token-trajectory-v54-live-mh4-local-20260922",
    ROOT / "jobs/exact-token-trajectory-v54-live-mh4-remote-147-20260922",
)


def task_name(trial: Path) -> str:
    return trial.name.split("__", 1)[0]


def selector_changed_incumbent(trial: Path) -> bool:
    events = trial / "agent/cumulative_mcmc_events.jsonl"
    if not events.exists():
        return False
    for line in events.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event") == "final_candidate_selected":
            return event.get("selected_candidate") != "incumbent"
    return False


def main() -> None:
    if DESTINATION.exists():
        raise RuntimeError(f"Destination already exists: {DESTINATION}")

    universe = [row["task"] for row in json.loads(UNIVERSE_MANIFEST.read_text())["tasks"]]
    trials = {}
    for source in SOURCES:
        for trial in source.glob("*__*"):
            task = task_name(trial)
            if task in trials:
                raise RuntimeError(f"Duplicate source trial for {task}: {trials[task]} and {trial}")
            trials[task] = trial

    rows = []
    retained = []
    for task in universe:
        trial = trials.get(task)
        reasons = []
        reward = None
        if trial is None:
            reasons.append("not_started")
        else:
            reward_path = trial / "verifier/reward.txt"
            result_path = trial / "result.json"
            if not reward_path.exists() or not result_path.exists():
                reasons.append("unfinished")
            else:
                json.loads(result_path.read_text())
                reward = float(reward_path.read_text().strip())
                if selector_changed_incumbent(trial):
                    reasons.append("post_mh_selector_changed_incumbent")
        row = {
            "task": task,
            "source": str(trial) if trial else None,
            "reward": reward,
            "reasons": reasons,
            "rerun": bool(reasons),
        }
        rows.append(row)
        if not reasons:
            retained.append(row)

    if len(rows) != 89 or len({row["task"] for row in rows}) != 89:
        raise RuntimeError("Expected exactly 89 unique Terminal-Bench tasks")

    DESTINATION.mkdir(parents=True)
    retained_rows = []
    for row in retained:
        source = Path(row["source"])
        destination = DESTINATION / source.name
        shutil.copytree(source, destination, symlinks=True)
        copied_reward = float((destination / "verifier/reward.txt").read_text().strip())
        if copied_reward != row["reward"]:
            raise RuntimeError(f"Reward changed while copying {row['task']}")
        retained_rows.append({**row, "trial": destination.name})

    counts = {
        "total": len(rows),
        "retained": len(retained_rows),
        "retained_success": sum(row["reward"] == 1.0 for row in retained_rows),
        "retained_failure": sum(row["reward"] == 0.0 for row in retained_rows),
        "rerun": sum(row["rerun"] for row in rows),
        "selector_affected": sum(
            "post_mh_selector_changed_incumbent" in row["reasons"] for row in rows
        ),
        "unfinished": sum("unfinished" in row["reasons"] for row in rows),
        "not_started": sum("not_started" in row["reasons"] for row in rows),
    }
    output = {
        "selection_rule": (
            "retain completed trials only when post-MH selection did not replace the incumbent; "
            "rerun selector-affected, unfinished, and not-started tasks with selector disabled"
        ),
        "implementation_version": "2026.09.22.2",
        "sampling_seed": 20260953,
        "mcmc_steps": 4,
        "final_candidate_selection": False,
        "counts": counts,
        "tasks": rows,
        "retained_results": retained_rows,
    }
    MANIFEST.write_text(json.dumps(output, indent=2) + "\n")
    (DESTINATION / "selection_manifest.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
