"""Retry the two v58 disk-full trials with guarded VM checkpoints."""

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


JOB_NAME = "exact-token-trajectory-v59-disk-guard-two-20260924"
TASKS = {"caffe-cifar-10", "mteb-leaderboard"}


def build_config() -> JobConfig:
    source, _ = build_v58()
    raw = source.model_dump(mode="json")
    selected = [
        name for name in raw["datasets"][0]["task_names"]
        if name.rsplit("/", 1)[-1] in TASKS
    ]
    if {name.rsplit("/", 1)[-1] for name in selected} != TASKS:
        raise RuntimeError("v59 disk-guard task set is incomplete")
    raw["job_name"] = JOB_NAME
    raw["datasets"][0]["task_names"] = selected
    raw["n_concurrent_trials"] = 2
    raw["agents"][0]["name"] = "v59-exact-token-mh4-disk-guard"
    raw["agents"][0]["n_concurrent"] = 2
    raw["agents"][0]["concurrency_group"] = "v59-local-tp8-disk-guard"
    raw["agents"][0]["kwargs"]["checkpoint_min_free_gib"] = 20.0
    return JobConfig.model_validate(raw)


async def run(plan_only: bool) -> None:
    config = build_config()
    print(json.dumps({
        "job": JOB_NAME,
        "tasks": config.datasets[0].task_names,
        "checkpoint_min_free_gib": config.agents[0].kwargs["checkpoint_min_free_gib"],
        "concurrency": config.n_concurrent_trials,
    }), flush=True)
    if plan_only:
        return
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path,
    )
    job = await Job.create(config)
    if len(job) != len(TASKS):
        raise RuntimeError(f"Expected {len(TASKS)} trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-only", action="store_true")
    arguments = parser.parse_args()
    asyncio.run(run(arguments.plan_only))
