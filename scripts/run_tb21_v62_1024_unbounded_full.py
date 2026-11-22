"""Run all TB2.1 tasks with unbounded 1024-token MCMC stages."""

from __future__ import annotations

import argparse
import asyncio
import json

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v44_exact_token_full import build_config as build_v44
from scripts.run_tb21_v57_mh4_long_cache import build_config as build_v57


JOB_NAME = "exact-token-trajectory-v62-1024-unbounded-local-tp8-20260924"
ENDPOINT = "http://127.0.0.1:8000/v1"
CONCURRENCY = 8


def build_config() -> JobConfig:
    raw = build_v57(0).model_dump(mode="json")
    all_tasks = build_v44().model_dump(mode="json")["datasets"][0]["task_names"]
    if len(all_tasks) != 89:
        raise RuntimeError(f"Expected 89 TB2.1 tasks, got {len(all_tasks)}")
    raw.update(job_name=JOB_NAME, n_concurrent_trials=CONCURRENCY, tasks=[], n_attempts=1)
    raw["datasets"][0]["task_names"] = all_tasks
    raw["retry"] = {
        "max_retries": 1,
        "include_exceptions": ["AgentBayTransportError", "AgentBayImagePreflightError"],
        "wait_multiplier": 2,
        "min_wait_sec": 30,
        "max_wait_sec": 120,
    }
    agent = raw["agents"][0]
    agent.update(
        name="v62-exact-token-mh4-1024-unbounded",
        n_concurrent=CONCURRENCY,
        concurrency_group="v62-local-tp8",
    )
    agent["kwargs"].update(
        api_base=ENDPOINT,
        block_size=1024,
        block_num=None,
        sampling_seed=20260962,
        checkpoint_min_free_gib=20.0,
    )
    agent["kwargs"]["llm_kwargs"]["native_generated_token_query"] = False
    raw["environment"].setdefault("kwargs", {}).update(
        manual_release=True,
        package_setup_timeout_sec=1800,
    )
    return JobConfig.model_validate(raw)


async def run(plan_only: bool) -> None:
    config = build_config()
    kwargs = config.agents[0].kwargs
    print(json.dumps({
        "job": JOB_NAME,
        "planned_tasks": len(config.datasets[0].task_names),
        "endpoint": ENDPOINT,
        "concurrency": config.n_concurrent_trials,
        "block_size": kwargs["block_size"],
        "block_count": kwargs["block_num"],
        "mcmc_steps": kwargs["mcmc_steps"],
        "sampling_budget_sec": kwargs["sampling_budget_sec"],
    }), flush=True)
    if plan_only:
        return
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path,
    )
    job = await Job.create(config)
    if len(job) != 89:
        raise RuntimeError(f"Expected 89 TB2.1 trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.plan_only))
