"""Run strict exact-token trajectory Power-MH on all 89 TB2.1 tasks."""

import asyncio
import json

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v42_exact_token_full import build_config as build_v42

JOB = "exact-token-trajectory-v43-full-4gpu-20260920-r3"


def build_config() -> JobConfig:
    raw = build_v42().model_dump(mode="json")
    raw["job_name"] = JOB
    raw["agents"][0].update(
        name="v43-exact-token-trajectory-full",
        concurrency_group="v43-exact-token-trajectory-gpu47",
    )
    return JobConfig.model_validate(raw)


async def run() -> None:
    config = build_config()
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path
    )
    job = await Job.create(config)
    kwargs = config.agents[0].kwargs
    print(json.dumps({
        "job": JOB,
        "planned_trials": len(job),
        "concurrent_trials": config.n_concurrent_trials,
        "gpus": [4, 5, 6, 7],
        "policy_token_block": kwargs["block_size"],
        "block_count": kwargs["block_num"],
        "mcmc_steps_per_block": kwargs["mcmc_steps"],
        "strict_restorable_turns": kwargs["require_restorable_turns"],
        "restorable_turn_timeout_sec": kwargs["restorable_turn_timeout_sec"],
        "noninteractive_pagers": "export after each tmux session starts",
    }), flush=True)
    if len(job) != 89:
        raise RuntimeError(f"Expected 89 TB2.1 trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    asyncio.run(run())
