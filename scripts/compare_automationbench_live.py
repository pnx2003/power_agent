"""Compare only task names completed by both live AutomationBench runs."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path("/cpfs01/pnx/automationbench-runs/matched-null-v4-20260924")
BASELINE = ROOT / "baseline/public-scored-600.progress.json"
POWER = ROOT / "power/power-scored.json"


def tasks(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    return {row["name"]: row for row in json.loads(path.read_text(encoding="utf-8"))["tasks"]}


def main() -> None:
    baseline = tasks(BASELINE)
    power = tasks(POWER)
    paired = sorted(baseline.keys() & power.keys())
    print(json.dumps({
        "baseline_completed": len(baseline),
        "power_completed": len(power),
        "paired_tasks": len(paired),
        "baseline_passed_on_paired": sum(bool(baseline[name]["passed"]) for name in paired),
        "power_passed_on_paired": sum(bool(power[name]["passed"]) for name in paired),
        "baseline_avg_score_on_paired": (
            sum(float(baseline[name]["score"]) for name in paired) / len(paired) if paired else None
        ),
        "power_avg_score_on_paired": (
            sum(float(power[name]["score"]) for name in paired) / len(paired) if paired else None
        ),
        "power_only_wins": [
            name for name in paired if power[name]["passed"] and not baseline[name]["passed"]
        ],
        "baseline_only_wins": [
            name for name in paired if baseline[name]["passed"] and not power[name]["passed"]
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
