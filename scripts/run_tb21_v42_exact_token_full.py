"""Run exact policy-token trajectory Power-MH on all 89 TB2.1 tasks."""

import asyncio
import json
from pathlib import Path

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v40_whole_trajectory_power_pilot import build_config as build_v40

JOB = "exact-token-trajectory-v42-full-4gpu-20260920"
ROOT = Path(__file__).resolve().parents[1]


def build_config() -> JobConfig:
    raw = build_v40().model_dump(mode="json")
    full = json.loads((ROOT / "configs/artifact_mcmc_v26_full_8gpu.json").read_text())
    raw.update(job_name=JOB, n_concurrent_trials=12, tasks=[], n_attempts=1)
    raw["datasets"][0]["task_names"] = full["datasets"][0]["task_names"]
    agent = raw["agents"][0]
    agent.update(
        name="v42-exact-token-trajectory-full",
        n_concurrent=12,
        concurrency_group="v42-exact-token-trajectory-gpu47",
        override_timeout_sec=14_400,
    )
    agent["kwargs"].update(
        api_base="http://127.0.0.1:18600/v1",
        block_size=2_048,
        block_num=96,
        mcmc_steps=2,
        sampling_seed=20260942,
        sampling_budget_sec=13_800,
        sampling_boundary_reserve_sec=900,
        proposal_timeout_sec=900,
        proposal_budget_fraction=0.5,
        require_restorable_turns=True,
        restorable_poll_interval_sec=5,
        # A live foreground action is allowed to finish until the global
        # sampling boundary. It still cannot be checkpointed while live.
        restorable_turn_timeout_sec=None,
    )
    agent["kwargs"]["llm_kwargs"].update(
        max_tokens=80_000,
        request_timeout_sec=3_600,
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
        "concurrent_trials": config.n_concurrent_trials,
        "gpus": [4, 5, 6, 7],
        "api_base": "http://127.0.0.1:18600/v1",
        "policy_token_block": 2_048,
        "block_count": 96,
        "nominal_policy_token_budget": 196_608,
        "mcmc_steps_per_block": 2,
        "alpha": 2,
        "proposal_temperature": 0.5,
        "cut": "uniform exact policy-token position",
        "snapshot_contract": "fail closed until every executed action is quiescent",
    }), flush=True)
    if len(job) != 89:
        raise RuntimeError(f"Expected 89 TB2.1 trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    asyncio.run(run())
