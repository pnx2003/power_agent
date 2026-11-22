"""Retry the eight v58 trials interrupted to replace its in-memory queue."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v58_local_tp8_refill import build_config as build_v58
from scripts.run_tb21_v59_disk_guard_two import TASKS as V59_TASKS


JOB_NAME = "exact-token-trajectory-v61-disk-guard-interrupted-20260924"
V58_JOB_NAME = "exact-token-trajectory-v58-mh4-local-tp8-refill-20260924"
CONCURRENCY = 8


def build_config() -> tuple[JobConfig, list[str]]:
    source, selected = build_v58()
    interrupted = {
        path.name.rsplit("__", 1)[0]
        for path in (ROOT / "jobs" / V58_JOB_NAME).iterdir()
        if path.is_dir() and "__" in path.name and not (path / "result.json").is_file()
    }
    interrupted.difference_update(V59_TASKS)
    tasks = [name for name in selected if name in interrupted]
    if len(tasks) != 8:
        raise RuntimeError(f"Expected eight interrupted v58 tasks, found {len(tasks)}")
    raw = source.model_dump(mode="json")
    raw["job_name"] = JOB_NAME
    raw["datasets"][0]["task_names"] = tasks
    raw["n_concurrent_trials"] = CONCURRENCY
    raw["agents"][0].update(
        name="v61-exact-token-mh4-disk-guard",
        n_concurrent=CONCURRENCY,
        concurrency_group="v61-local-tp8-disk-guard",
    )
    raw["agents"][0]["kwargs"]["checkpoint_min_free_gib"] = 20.0
    return JobConfig.model_validate(raw), tasks


async def run(plan_only: bool) -> None:
    config, tasks = build_config()
    print(json.dumps({
        "job": JOB_NAME,
        "tasks": tasks,
        "planned_trials": len(tasks),
        "concurrency": CONCURRENCY,
        "checkpoint_min_free_gib": config.agents[0].kwargs["checkpoint_min_free_gib"],
    }), flush=True)
    if plan_only:
        return
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path,
    )
    job = await Job.create(config)
    if len(job) != len(tasks):
        raise RuntimeError(f"Expected {len(tasks)} trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-only", action="store_true")
    arguments = parser.parse_args()
    asyncio.run(run(arguments.plan_only))
