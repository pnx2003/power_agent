"""Rerun QEMU tasks after the canonical shell snapshot compatibility fix."""

import asyncio
import json

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v42_exact_token_full import build_config as build_v42


JOB = "exact-token-trajectory-v42-qemu-rerun-20260920"


def build_config() -> JobConfig:
    raw = build_v42().model_dump(mode="json")
    raw.update(job_name=JOB, n_concurrent_trials=2, tasks=[], n_attempts=1)
    raw["datasets"][0]["task_names"] = ["qemu-alpine-ssh", "qemu-startup"]
    agent = raw["agents"][0]
    agent.update(
        name="v42-exact-token-trajectory-qemu-rerun",
        n_concurrent=2,
        concurrency_group="v42-exact-token-trajectory-qemu-rerun-gpu47",
    )
    return JobConfig.model_validate(raw)


async def run() -> None:
    config = build_config()
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path
    )
    job = await Job.create(config)
    print(json.dumps({
        "job": JOB,
        "planned_trials": len(job),
        "tasks": ["qemu-alpine-ssh", "qemu-startup"],
        "snapshot_contract": "strict quiescent snapshots",
    }), flush=True)
    if len(job) != 2:
        raise RuntimeError(f"Expected two QEMU trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    asyncio.run(run())
