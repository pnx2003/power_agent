"""Refill v57 TB2.1 trials without valid scores on the local 8-GPU server."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v44_exact_token_full import build_config as build_v44
from scripts.run_tb21_v57_mh4_long_cache import build_config as build_v57


SOURCE_JOBS = (
    "exact-token-trajectory-v57-v61-valid-merged-20260924",
)
JOB_NAME = "exact-token-trajectory-v58-mh4-local-tp8-refill-20260924"
ENDPOINT = "http://127.0.0.1:8000/v1"
CONCURRENCY = 8


def valid_task_names() -> set[str]:
    completed: set[str] = set()
    for job_name in SOURCE_JOBS:
        for path in (ROOT / "jobs" / job_name).glob("*/result.json"):
            result = json.loads(path.read_text(encoding="utf-8"))
            rewards = (result.get("verifier_result") or {}).get("rewards") or {}
            reward = rewards.get("reward")
            if result.get("exception_info") is None and isinstance(reward, (int, float)) and math.isfinite(reward):
                completed.add(str(result["task_name"]).rsplit("/", 1)[-1])
    return completed


def build_config() -> tuple[JobConfig, list[str]]:
    raw = build_v57(0).model_dump(mode="json")
    all_tasks = build_v44().model_dump(mode="json")["datasets"][0]["task_names"]
    if len(all_tasks) != 89:
        raise RuntimeError(f"Expected 89 TB2.1 tasks, got {len(all_tasks)}")
    completed = valid_task_names()
    selected = [task for task in all_tasks if task.rsplit("/", 1)[-1] not in completed]
    if len(selected) + len(completed) != len(all_tasks):
        raise RuntimeError("Completed and selected task sets do not cover the dataset")

    raw.update(job_name=JOB_NAME, n_concurrent_trials=CONCURRENCY, tasks=[], n_attempts=1)
    raw["datasets"][0]["task_names"] = selected
    raw["retry"] = {
        "max_retries": 1,
        "include_exceptions": ["AgentBayTransportError", "AgentBayImagePreflightError"],
        "wait_multiplier": 2,
        "min_wait_sec": 30,
        "max_wait_sec": 120,
    }
    agent = raw["agents"][0]
    agent.update(
        name="v58-exact-token-mh4-local-tp8",
        n_concurrent=CONCURRENCY,
        concurrency_group="v58-local-tp8",
    )
    agent["kwargs"]["api_base"] = ENDPOINT
    agent["kwargs"]["llm_kwargs"]["native_generated_token_query"] = False
    raw["environment"].setdefault("kwargs", {}).update(
        manual_release=True,
        package_setup_timeout_sec=1800,
    )
    return JobConfig.model_validate(raw), selected


async def run(plan_only: bool) -> None:
    config, tasks = build_config()
    print(json.dumps({
        "job": JOB_NAME,
        "endpoint": ENDPOINT,
        "tasks": [task.rsplit("/", 1)[-1] for task in tasks],
        "planned_trials": len(tasks),
        "concurrency": CONCURRENCY,
        "mcmc_steps": config.agents[0].kwargs["mcmc_steps"],
        "native_generated_token_query": config.agents[0].kwargs["llm_kwargs"]["native_generated_token_query"],
    }), flush=True)
    if plan_only or not tasks:
        return
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path
    )
    job = await Job.create(config)
    if len(job) != len(tasks):
        raise RuntimeError(f"Expected {len(tasks)} trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.plan_only))
