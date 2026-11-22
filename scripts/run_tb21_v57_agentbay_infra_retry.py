"""Retry the four v57 trials that failed in AgentBay infrastructure."""

import argparse
import asyncio
import json

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v57_mh4_long_cache import build_config as build_v57


RETRY_TASKS = {
    "mteb-leaderboard",
    "train-fasttext",
    "write-compressor",
    "torch-pipeline-parallelism",
}
JOB_NAME = "exact-token-trajectory-v57-agentbay-infra-retry-20260923-r2"
ENDPOINT = "http://109.22.128.147:18600/v1"
CONCURRENCY = 2


def build_config() -> JobConfig:
    raw = build_v57(1).model_dump(mode="json")
    all_tasks = list(raw["datasets"][0]["task_names"])
    selected_tasks = [
        task for task in all_tasks if task.rsplit("/", 1)[-1] in RETRY_TASKS
    ]
    selected_names = {task.rsplit("/", 1)[-1] for task in selected_tasks}
    if selected_names != RETRY_TASKS:
        raise RuntimeError(
            f"Could not resolve requested tasks: {sorted(RETRY_TASKS - selected_names)}"
        )

    raw.update(
        job_name=JOB_NAME,
        n_concurrent_trials=CONCURRENCY,
        n_attempts=1,
        tasks=[],
    )
    raw["datasets"][0]["task_names"] = selected_tasks
    raw["retry"] = {
        "max_retries": 1,
        "include_exceptions": [
            "AgentBayTransportError",
            "AgentBayImagePreflightError",
        ],
        "wait_multiplier": 2,
        "min_wait_sec": 30,
        "max_wait_sec": 120,
    }

    agent = raw["agents"][0]
    agent.update(
        name="v57-exact-token-mh4-agentbay-infra-retry",
        n_concurrent=CONCURRENCY,
        concurrency_group="v57-agentbay-infra-retry-147",
    )
    agent["kwargs"]["api_base"] = ENDPOINT
    agent["kwargs"]["llm_kwargs"]["native_generated_token_query"] = False

    environment_kwargs = raw["environment"].setdefault("kwargs", {})
    environment_kwargs.update(
        manual_release=True,
        package_setup_timeout_sec=1800,
    )
    return JobConfig.model_validate(raw)


async def run() -> None:
    config = build_config()
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path
    )
    job = await Job.create(config)
    print(
        json.dumps(
            {
                "job": config.job_name,
                "planned_trials": len(job),
                "tasks": sorted(RETRY_TASKS),
                "concurrency": CONCURRENCY,
                "endpoint": ENDPOINT,
                "max_retries": config.retry.max_retries,
                "retry_exceptions": sorted(config.retry.include_exceptions or []),
                "manual_release": config.environment.kwargs.get(
                    "manual_release"
                ),
                "package_setup_timeout_sec": config.environment.kwargs.get(
                    "package_setup_timeout_sec"
                ),
                "outer_agent_timeout_sec": config.agents[0].override_timeout_sec,
            }
        ),
        flush=True,
    )
    if len(job) != len(RETRY_TASKS):
        raise RuntimeError(f"Expected four retry trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    asyncio.run(run())
