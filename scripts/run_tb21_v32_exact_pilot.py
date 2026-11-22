"""Run a paper-target trajectory-power pilot on v31 regressions."""

import asyncio
import copy
import json
from pathlib import Path

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig


ROOT = Path(__file__).resolve().parents[1]
JOB = "artifact-mcmc-power-v32-exact-pilot-20260916"
TASKS = [
    "bn-fit-modify",
    "caffe-cifar-10",
    "git-multibranch",
    "large-scale-text-editing",
    "llm-inference-batching-scheduler",
    "nginx-request-logging",
    "password-recovery",
    "portfolio-optimization",
    "rstan-to-pystan",
]


def build_config():
    full = json.loads((ROOT / "configs/artifact_mcmc_v26_full_8gpu.json").read_text())
    factorial = json.loads(
        (ROOT / "configs/artifact_mcmc_v29_factorial_8gpu.json").read_text()
    )
    template = next(agent for agent in factorial["agents"] if agent["name"] == "v29-mcmc")
    agent = copy.deepcopy(template)
    agent.update(
        name="v32-exact-trajectory-power",
        import_path=(
            "power_agent.factorial_artifact_mcmc_power:ExactTrajectoryPowerMCMC"
        ),
        n_concurrent=4,
        concurrency_group="v32-exact-pilot-gpu47",
        override_timeout_sec=11400,
    )
    agent["kwargs"].update(
        api_base="http://127.0.0.1:8000/v1",
        block_size=4,
        block_num=25,
        mcmc_steps=10,
        fixed_alpha=4,
        proposal_temperature=0.25,
        sampling_seed=20260922,
        sampling_budget_sec=10800,
        sampling_boundary_reserve_sec=600,
        defer_mcmc_while_busy=True,
        length_normalize_scores=False,
        token_block_mode=False,
        trajectory_score_mode="token_sum",
        repetition_penalty=0,
        recent_cut_probability=0,
        recent_cut_limit=4,
        final_candidate_selection=False,
        proposal_timeout_sec=900,
        proposal_budget_fraction=0.75,
    )
    full.update(
        job_name=JOB,
        n_concurrent_trials=4,
        agents=[agent],
        tasks=[],
        n_attempts=1,
    )
    full["datasets"][0]["task_names"] = TASKS
    return JobConfig.model_validate(full)


async def run():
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
        "gpus": [0, 1, 2, 3],
        "api_base": "http://127.0.0.1:8000/v1",
        "kernel": {
            "target": "p(agent_action_tokens)^4",
            "proposal_temperature": 0.25,
            "cut_distribution": "uniform_over_restorable_agent_turns",
            "block_size_agent_turns": 4,
            "mcmc_steps": 10,
            "review_or_verifier_in_search": False,
        },
    }), flush=True)
    if len(job) != len(TASKS):
        raise RuntimeError(f"Expected {len(TASKS)} trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    asyncio.run(run())
