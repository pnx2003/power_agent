"""Run one strict per-turn Power-MH alpha on all TerminalBench 2.1 tasks."""

import argparse
import asyncio
import json
import math

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v38_paper_exact_512_full import build_config as build_v38


def alpha_tag(alpha: float) -> str:
    return f"{alpha:g}".replace(".", "p")


def build_config(alpha: float) -> JobConfig:
    if not math.isfinite(alpha) or alpha < 1.0:
        raise ValueError("alpha must be finite and at least 1")

    raw = build_v38().model_dump(mode="json")
    tag = alpha_tag(alpha)
    job_name = f"paper-exact-512-v39-alpha{tag}-full-4gpu-20260918"
    agent = raw["agents"][0]
    agent.update(
        name=f"v39-paper-exact-512-alpha{tag}",
        n_concurrent=12,
        concurrency_group=f"v39-paper-exact-512-alpha{tag}-gpu03",
    )
    llm = agent["kwargs"]["llm_kwargs"]
    llm.update(
        power_alpha=alpha,
        power_proposal_temperature=1.0 / alpha,
        # Keep the random stream paired across alpha values.
        power_seed=20260927,
    )
    raw.update(job_name=job_name, n_concurrent_trials=12, agents=[agent], n_attempts=1)
    return JobConfig.model_validate(raw)


async def run(alpha: float) -> None:
    config = build_config(alpha)
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path
    )
    job = await Job.create(config)
    llm = config.agents[0].kwargs["llm_kwargs"]
    print(json.dumps({
        "job": config.job_name,
        "planned_trials": len(job),
        "concurrent_trials": config.n_concurrent_trials,
        "gpus": [0, 1, 2, 3],
        "kernel": "authors_mcmc_power_samp_exact",
        "alpha": llm["power_alpha"],
        "proposal_temperature": llm["power_proposal_temperature"],
        "max_tokens": llm["power_max_tokens"],
        "block_count": llm["power_block_count"],
        "block_tokens": llm["power_max_tokens"] // llm["power_block_count"],
        "mcmc_steps_per_block": llm["power_mcmc_steps"],
        "seed": llm["power_seed"],
    }), flush=True)
    if len(job) != 89:
        raise RuntimeError(f"Expected 89 TB2.1 trials, resolved {len(job)}")
    await job.run()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(run(parse_args().alpha))
