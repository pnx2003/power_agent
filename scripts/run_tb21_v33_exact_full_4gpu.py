"""Run exact trajectory power MCMC on all 89 TerminalBench 2.1 tasks."""

import asyncio
import json
from pathlib import Path

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v32_exact_pilot import build_config as build_pilot_config


JOB = "artifact-mcmc-power-v33-exact-full-4gpu-20260916"
ROOT = Path(__file__).resolve().parents[1]


def build_config():
    config = build_pilot_config().model_dump(mode="json")
    full = json.loads((ROOT / "configs/artifact_mcmc_v26_full_8gpu.json").read_text())
    config.update(job_name=JOB, n_concurrent_trials=12, tasks=[], n_attempts=1)
    agent = config["agents"][0]
    agent.update(
        name="v33-exact-trajectory-power-full",
        n_concurrent=12,
        concurrency_group="v33-exact-full-gpu03",
    )
    config["datasets"][0]["task_names"] = full["datasets"][0]["task_names"]
    return JobConfig.model_validate(config)


async def run():
    config = build_config()
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path
    )
    job = await Job.create(config)
    agent = config.agents[0]
    print(json.dumps({
        "job": JOB,
        "planned_trials": len(job),
        "concurrent_trials": config.n_concurrent_trials,
        "gpus": [0, 1, 2, 3],
        "api_base": agent.kwargs["api_base"],
        "pilot_source": "artifact-mcmc-power-v32-exact-pilot-20260916",
        "kernel": {
            "target": "p(agent_action_tokens)^4",
            "proposal_temperature": 0.25,
            "cut_distribution": "uniform_over_restorable_agent_turns",
            "block_size_agent_turns": 4,
            "mcmc_steps": 10,
            "review_or_verifier_in_search": False,
        },
    }), flush=True)
    if len(job) != 89:
        raise RuntimeError(f"Expected 89 TB2.1 trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    asyncio.run(run())
