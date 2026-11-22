"""Report the 89 TB2.1 tasks across v57 and disk-guard refill jobs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "jobs"
SOURCE_JOBS = (
    "exact-token-trajectory-v57-mh4-long-cache-local-20260922",
    "exact-token-trajectory-v57-mh4-long-cache-remote-147-20260922",
    "exact-token-trajectory-v57-agentbay-infra-retry-20260923",
    "exact-token-trajectory-v57-agentbay-infra-retry-20260923-r2",
    "exact-token-trajectory-v58-mh4-local-tp8-refill-20260924",
    "exact-token-trajectory-v59-disk-guard-two-20260924",
    "exact-token-trajectory-v60-disk-guard-pending-20260924",
    "exact-token-trajectory-v61-disk-guard-interrupted-20260924",
)
ACTIVE_JOBS = SOURCE_JOBS[-3:]
BASELINE = Path("/cpfs01/pnx/terminal-bench-2-1/jobs/tb-2-1-qwen-full2")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def task_name(value: str) -> str:
    return value.rsplit("/", 1)[-1]


def reward(result: dict) -> float | None:
    value = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    if result.get("exception_info") is not None:
        return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def report() -> dict:
    manifest = []
    for name in SOURCE_JOBS[:2]:
        manifest.extend(read_json(JOBS / name / "config.json")["datasets"][0]["task_names"])
    names = [task_name(name) for name in manifest]
    if len(names) != 89 or len(set(names)) != 89:
        raise RuntimeError("v57 source jobs do not define 89 unique tasks")

    attempts: dict[str, list[tuple[Path, dict]]] = {name: [] for name in names}
    for job in SOURCE_JOBS:
        for path in (JOBS / job).glob("*/result.json"):
            item = read_json(path)
            name = task_name(item["task_name"])
            if name in attempts:
                attempts[name].append((path, item))

    active: dict[str, str] = {}
    for job in ACTIVE_JOBS:
        directory = JOBS / job
        if not directory.is_dir():
            continue
        for name in read_json(directory / "config.json")["datasets"][0]["task_names"]:
            active[task_name(name)] = "pending"
        for path in directory.iterdir():
            if path.is_dir() and "__" in path.name and not (path / "result.json").is_file():
                active[task_name(path.name.rsplit("__", 1)[0])] = "running"

    baseline = {
        task_name(item["task_name"]): item
        for path in BASELINE.glob("*/result.json")
        for item in [read_json(path)]
    }
    rows = []
    for name in names:
        valid = [(path, item) for path, item in attempts[name] if reward(item) is not None]
        if valid:
            path, item = max(valid, key=lambda entry: entry[0].stat().st_mtime)
            status = "scored"
        else:
            path, item = max(attempts[name], key=lambda entry: entry[0].stat().st_mtime) if attempts[name] else (None, None)
            status = active.get(name, "error" if item is not None else "missing")
        baseline_result = baseline.get(name, {})
        baseline_score = reward(baseline_result)
        rows.append({
            "task": name,
            "status": status,
            "score": reward(item) if status == "scored" else None,
            "source": str(path.parent.parent.name) if path is not None else None,
            "latest_error": (item.get("exception_info") or {}).get("exception_type") if item else None,
            "full2_score": baseline_score,
            "full2_error": (baseline_result.get("exception_info") or {}).get("exception_type"),
        })

    scored = [row for row in rows if row["status"] == "scored"]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total": len(rows),
            "scored": len(scored),
            "passed": sum(row["score"] > 0 for row in scored),
            "running": sum(row["status"] == "running" for row in rows),
            "pending": sum(row["status"] == "pending" for row in rows),
            "errored_uncovered": sum(row["status"] == "error" for row in rows),
            "full2_passed_all_89": sum(bool(row["full2_score"]) for row in rows),
            "full2_passed_on_scored_subset": sum(bool(row["full2_score"]) for row in scored),
        },
        "tasks": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = report()
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False))
