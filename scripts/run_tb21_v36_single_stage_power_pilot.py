"""Run the five-task single-stage, terminal-constrained Power-MH pilot."""

import asyncio
import copy
import json

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v32_exact_pilot import build_config as build_template
from scripts.run_tb21_v35_per_decode_power_pilot import TASKS


JOB = "single-stage-power-v36-pilot-20260917"


def build_config() -> JobConfig:
    raw = build_template().model_dump(mode="json")
    agent = copy.deepcopy(raw["agents"][0])
    agent.update(
        name="v36-single-stage-power",
        import_path="research.agents.power_sampling_terminus:StepwisePowerTerminus",
        n_concurrent=5,
        concurrency_group="v36-single-stage-power-gpu03",
        override_timeout_sec=11_400,
    )
    agent["kwargs"] = {
        "api_base": "http://127.0.0.1:8000/v1",
        "record_terminal_session": False,
        "collect_rollout_details": True,
        "max_turns": 1_000_000,
        "llm_kwargs": {
            "tokenizer_path": "/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B",
            "power_alpha": 2.0,
            "power_proposal_temperature": 0.5,
            "power_max_tokens": 80_000,
            "power_block_count": 1,
            "power_mcmc_steps": 10,
            "power_seed": 20260925,
            "power_paper_exact": False,
            "power_sglang_dual_logprobs": True,
            "power_require_complete_actions": True,
            "serialize_actions": False,
            "canonicalize_sampled_actions": True,
            "ordinary_fallback_max_tokens": 8_192,
            "ordinary_fallback_temperature": 1.0,
            "request_timeout_sec": 3_600,
            "max_input_tokens": 262_144,
        },
    }
    raw.update(
        job_name=JOB,
        n_concurrent_trials=5,
        agents=[agent],
        tasks=[],
        n_attempts=1,
    )
    raw["datasets"][0]["task_names"] = TASKS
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
        "tasks": TASKS,
        "concurrent_trials": config.n_concurrent_trials,
        "sampling_unit": "one_complete_agent_decode",
        "environment_branches": 1,
        "target": "p(action_tokens | current_history_and_observation)^2",
        "proposal_temperature": 0.5,
        "max_tokens": 80_000,
        "block_count": 1,
        "mcmc_steps_per_turn": 10,
        "require_complete_actions": True,
    }), flush=True)
    if len(job) != len(TASKS):
        raise RuntimeError(f"Expected {len(TASKS)} trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    asyncio.run(run())
