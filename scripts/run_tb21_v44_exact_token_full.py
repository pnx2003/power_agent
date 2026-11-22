"""Run exact-token trajectory Power-MH without a global proposal quota."""

import asyncio
import json

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v43_exact_token_full import build_config as build_v43

JOB = "exact-token-trajectory-v44-full-4gpu-20260920-r2"


def build_config() -> JobConfig:
    raw = build_v43().model_dump(mode="json")
    raw["job_name"] = JOB
    raw["agents"][0].update(
        name="v44-exact-token-trajectory-full",
        concurrency_group="v44-exact-token-trajectory-gpu47",
    )
    raw["agents"][0]["kwargs"].update(
        proposal_budget_fraction=None,
        sampling_seed=20260944,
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
        "mcmc_steps_per_nonterminal_block": kwargs["mcmc_steps"],
        "mcmc_step_accounting": "completed MH transitions",
        "proposal_budget_cutoff": kwargs["proposal_budget_fraction"],
        "proposal_timeout_sec": kwargs["proposal_timeout_sec"],
        "global_sampling_budget_sec": kwargs["sampling_budget_sec"],
        "sampling_boundary_reserve_sec": kwargs["sampling_boundary_reserve_sec"],
    }), flush=True)
    if len(job) != 89:
        raise RuntimeError(f"Expected 89 TB2.1 trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    asyncio.run(run())
