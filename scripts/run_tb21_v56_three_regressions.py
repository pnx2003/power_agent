"""Rerun the three v55 regressions with live-process MCMC deferral."""

import asyncio
import json

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v55_mh4_no_selector import build_config as build_v55


TASKS = [
    "financial-document-processor",
    "llm-inference-batching-scheduler",
    "rstan-to-pystan",
]
JOB = "exact-token-trajectory-v56-busy-defer-three-20260922"


def build_config() -> JobConfig:
    raw = build_v55(0).model_dump(mode="json")
    raw.update(job_name=JOB, n_concurrent_trials=3, tasks=[], n_attempts=1)
    raw["datasets"][0]["task_names"] = TASKS
    agent = raw["agents"][0]
    agent.update(
        name="v56-exact-token-mh4-busy-defer",
        n_concurrent=3,
        concurrency_group="v56-three-local",
    )
    agent["kwargs"].update(
        api_base="http://127.0.0.1:8000/v1",
        sampling_seed=20260956,
        mcmc_steps=4,
        defer_mcmc_while_busy=True,
        final_candidate_selection=False,
    )
    return JobConfig.model_validate(raw)


async def run() -> None:
    config = build_config()
    EnvironmentFactory.run_preflight(
        type=config.environment.type,
        import_path=config.environment.import_path,
    )
    job = await Job.create(config)
    print(json.dumps({
        "job": JOB,
        "implementation_version": "2026.09.22.3",
        "planned_trials": len(job),
        "task_names": config.datasets[0].task_names,
        "mcmc_steps": 4,
        "sampling_seed": 20260956,
        "defer_mcmc_while_busy": True,
        "proposal_budget_fraction": config.agents[0].kwargs["proposal_budget_fraction"],
        "final_candidate_selection": False,
    }), flush=True)
    if len(job) != len(TASKS):
        raise RuntimeError(f"Expected {len(TASKS)} trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    asyncio.run(run())
