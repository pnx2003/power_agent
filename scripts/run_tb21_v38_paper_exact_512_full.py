"""Run authors-code-exact Power-MH independently inside every TB2.1 Agent turn."""

import asyncio
import json

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v37_block16_power_full import build_config as build_v37


JOB = "paper-exact-512-v38-full-4gpu-20260918-r1"


def build_config() -> JobConfig:
    raw = build_v37().model_dump(mode="json")
    agent = raw["agents"][0]
    agent.update(
        name="v38-paper-exact-512-full",
        n_concurrent=12,
        concurrency_group="v38-paper-exact-512-full-gpu03",
    )
    llm = agent["kwargs"]["llm_kwargs"]
    llm.update(
        power_alpha=2.0,
        power_proposal_temperature=0.5,
        power_max_tokens=8_192,
        power_block_count=16,
        power_mcmc_steps=10,
        power_seed=20260927,
        power_paper_exact=True,
        power_strict_official_reproduction=True,
        power_sglang_dual_logprobs=True,
        power_require_complete_actions=False,
        serialize_actions=False,
        canonicalize_sampled_actions=False,
    )
    llm.pop("power_turn_budget_sec", None)
    raw.update(job_name=JOB, n_concurrent_trials=12, agents=[agent], n_attempts=1)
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
        "concurrent_trials": config.n_concurrent_trials,
        "gpus": [0, 1, 2, 3],
        "sampling_unit": "one_complete_agent_turn",
        "kernel": "authors_mcmc_power_samp_exact",
        "target": "p(turn_tokens | current_history_and_observation)^2",
        "proposal_temperature": 0.5,
        "max_tokens": 8_192,
        "block_count": 16,
        "block_tokens": 512,
        "mcmc_steps_per_block": 10,
        "post_sampling_action_repair": False,
    }), flush=True)
    if len(job) != 89:
        raise RuntimeError(f"Expected 89 TB2.1 trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    asyncio.run(run())
