"""Archive scored Qwen3.5 TB2.1 trials without disturbing live jobs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "jobs"
TRASH = ROOT / ".trash" / "qwen35-tb21-consolidated-20260928"
GROUPS = {
    "power": {
        "destination": "tb21-qwen35-power-dual-cache-merged-20260928",
        "sources": (
            "tb21-qwen35-power-fast-localmix-r6",
            "tb21-qwen35-power-slow-localmix-r6",
            "tb21-qwen35-power-slow-context-fix-r5",
            "tb21-qwen35-power-qemu-infra-r5",
            "tb21-qwen35-power-fast-context-r4",
            "tb21-qwen35-power-slow-context-r4",
            "tb21-qwen35-power-local225-80k-dual-cache-refill-20260928-r3",
            "tb21-qwen35-power-local225-8192-cap-feedback-refill-20260928-r2",
            "tb21-qwen35-power-8192-cap-feedback-feal-20260928-r1",
            "tb21-qwen35-power-local225-8192-dual-refill-20260928-r1",
            "tb21-qwen35-power-32768-feal-dual-20260928-r1",
            "tb21-qwen35-power-local225-8192-refill-20260928-r1",
            "tb21-qwen35-power-remote206-diagnostics-refill-20260928-r1",
            "tb21-qwen35-power-remote206-dual-cache-v2",
            "tb21-qwen35-power-remote206-dual-cache-v1",
            "tb21-qwen35-power-mh4-1024-unbounded-full-20260926-r1",
        ),
        "stopped": (
            "tb21-qwen35-power-local225-8192-dual-refill-20260928-r1",
            "tb21-qwen35-power-32768-feal-dual-20260928-r1",
            "tb21-qwen35-power-local225-8192-refill-20260928-r1",
            "tb21-qwen35-power-remote206-diagnostics-refill-20260928-r1",
            "tb21-qwen35-power-remote206-dual-cache-v2",
            "tb21-qwen35-power-remote206-dual-cache-v1",
            "tb21-qwen35-power-mh4-1024-unbounded-full-20260926-r1",
        ),
    },
    "base": {
        "destination": "tb21-qwen35-base-merged-20260928",
        "sources": (
            "tb21-qwen35-base-fast-context-r4",
            "tb21-qwen35-base-slow-context-r4",
            "tb21-qwen35-base-local225-80k-refill-20260928-r3",
            "tb21-qwen35-base-local225-8192-dual-refill-20260928-r2",
            "tb21-qwen35-base-local225-8192-dual-refill-20260928-r1",
            "tb21-qwen35-base-local225-8192-refill-20260928-r1",
            "tb21-qwen35-base-8way-refill-20260928-r1",
            "tb21-qwen35-base-qemu-infra-retry-20260928-r1",
            "tb21-qwen35-base-context-fix-refill-20260928-r1",
            "tb21-qwen35-base-full-20260926-r1",
        ),
        "stopped": (
            "tb21-qwen35-base-local225-8192-dual-refill-20260928-r1",
            "tb21-qwen35-base-local225-8192-refill-20260928-r1",
            "tb21-qwen35-base-qemu-infra-retry-20260928-r1",
            "tb21-qwen35-base-context-fix-refill-20260928-r1",
            "tb21-qwen35-base-full-20260926-r1",
        ),
    },
}


def valid_result(path: Path) -> tuple[str, float] | None:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        reward = result["verifier_result"]["rewards"]["reward"]
        reward_file = float((path.parent / "verifier/reward.txt").read_text())
    except (OSError, ValueError, KeyError, TypeError):
        return None
    task = str(result.get("task_name") or "").rsplit("/", 1)[-1]
    if (
        result.get("exception_info") is not None
        or not result.get("finished_at")
        or not task
        or isinstance(reward, bool)
        or not isinstance(reward, (int, float))
        or not math.isfinite(reward)
        or reward != reward_file
    ):
        return None
    return task, float(reward)


def source_path(name: str) -> Path:
    path = JOBS / name
    if path.is_dir():
        return path
    archived = TRASH / name
    if archived.is_dir():
        return archived
    return path


def active_job_names() -> set[str]:
    output = subprocess.check_output(["ps", "-eo", "args="], text=True)
    active = set()
    for line in output.splitlines():
        if "scripts.run_tb21_qwen35_full" not in line:
            continue
        parts = line.split()
        if "--job-name" in parts:
            active.add(parts[parts.index("--job-name") + 1])
    return active


def consolidate(group: str) -> dict:
    spec = GROUPS[group]
    destination = JOBS / spec["destination"]
    destination.mkdir(exist_ok=True)
    metadata = destination / "_source_job_metadata"
    metadata.mkdir(exist_ok=True)
    manifest_path = destination / "selection_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {"selected": []}
    )
    selected = {row["task"]: row for row in manifest["selected"]}
    for name in spec["sources"]:
        source = source_path(name)
        if not source.is_dir():
            continue
        info = metadata / name
        info.mkdir(exist_ok=True)
        for filename in ("config.json", "result.json"):
            original = source / filename
            target = info / filename
            if original.is_file() and not target.exists():
                shutil.copy2(original, target)
        for result_path in sorted(source.glob("*/result.json")):
            checked = valid_result(result_path)
            if checked is None:
                continue
            task, reward = checked
            if task in selected:
                continue
            trial = result_path.parent
            target = destination / trial.name
            if target.exists():
                raise RuntimeError(f"Archive trial collision: {target}")
            shutil.copytree(trial, target, copy_function=os.link, symlinks=True)
            if valid_result(target / "result.json") != checked:
                raise RuntimeError(f"Archived result differs: {task}")
            selected[task] = {
                "task": task,
                "reward": reward,
                "trial": trial.name,
                "source_job": name,
                "result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
            }
    rows = [selected[task] for task in sorted(selected)]
    manifest = {
        "created_or_refreshed_at": datetime.now(timezone.utc).isoformat(),
        "selection_rule": "first valid completed trial by listed source order; never choose by reward",
        "sources": list(spec["sources"]),
        "task_count": len(rows),
        "passed_count": sum(row["reward"] == 1.0 for row in rows),
        "selected": rows,
        "notes": (
            "Results include both 8192- and 80000-token per-turn caps. "
            "Results retain their source configuration for per-task provenance."
            if group == "base" else
            "Results include both 8192- and 80000-token per-turn caps. "
            "Power sources also differ in cut kernels (uniform or corrected local/global mixture). "
            "Results retain their source configuration for per-task provenance."
        ),
    }
    temporary = manifest_path.with_name(f".{manifest_path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    return manifest


def archive_stopped(group: str) -> list[str]:
    spec = GROUPS[group]
    manifest = json.loads(
        (JOBS / spec["destination"] / "selection_manifest.json").read_text(encoding="utf-8")
    )
    selected = {row["task"]: row for row in manifest["selected"]}
    active = active_job_names()
    moved = []
    for name in spec["stopped"]:
        if name in active:
            raise RuntimeError(f"Refusing to move a running job: {name}")
        source = JOBS / name
        if not source.is_dir():
            continue
        target = TRASH / name
        if target.exists():
            raise RuntimeError(f"Trash path already exists: {target}")
        for result_path in source.glob("*/result.json"):
            checked = valid_result(result_path)
            if checked is None:
                continue
            task, reward = checked
            row = selected.get(task)
            if row is None or row["reward"] != reward:
                raise RuntimeError(f"Valid trial not represented in archive: {result_path}")
            archived = JOBS / spec["destination"] / row["trial"] / "result.json"
            if valid_result(archived) != checked:
                raise RuntimeError(f"Archived trial failed verification: {archived}")
        TRASH.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
        moved.append(name)
    return moved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-stopped", action="store_true")
    args = parser.parse_args()
    output = {}
    for group in GROUPS:
        manifest = consolidate(group)
        moved = archive_stopped(group) if args.archive_stopped else []
        output[group] = {
            "destination": str(JOBS / GROUPS[group]["destination"]),
            "task_count": manifest["task_count"],
            "passed_count": manifest["passed_count"],
            "moved_to_trash": moved,
        }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
