"""Run 16-block within-turn Power-MH on all 89 TerminalBench 2.1 tasks."""

import asyncio
import json
from pathlib import Path

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v36_single_stage_power_pilot import build_config as build_pilot


ROOT = Path(__file__).resolve().parents[1]
JOB = "block16-power-v37-full-4gpu-20260917"


def build_config() -> JobConfig:
    raw = build_pilot().model_dump(mode="json")
    full = json.loads((ROOT / "configs/artifact_mcmc_v26_full_8gpu.json").read_text())
    agent = raw["agents"][0]
    agent.update(
        name="v37-block16-power-full",
        n_concurrent=12,
        concurrency_group="v37-block16-power-full-gpu03",
    )
    agent["kwargs"]["llm_kwargs"].update(
        power_block_count=16,
        power_seed=20260926,
    )
    raw.update(
        job_name=JOB,
        n_concurrent_trials=12,
        agents=[agent],
        tasks=[],
        n_attempts=1,
    )
    raw["datasets"][0]["task_names"] = full["datasets"][0]["task_names"]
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
        "sampling_unit": "one_complete_agent_decode",
        "environment_branches": 1,
        "target": "p(action_tokens | current_history_and_observation)^2",
        "proposal_temperature": 0.5,
        "max_tokens": 80_000,
        "block_count": 16,
        "block_tokens": 5_000,
        "mcmc_steps_per_block": 10,
        "require_complete_final_action": True,
    }), flush=True)
    if len(job) != 89:
        raise RuntimeError(f"Expected 89 TB2.1 trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    asyncio.run(run())
