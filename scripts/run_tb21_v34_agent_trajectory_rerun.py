"""Rerun v33 regressions with Agent-adapted trajectory search and review."""

import asyncio

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v32_exact_pilot import build_config as build_pilot_config


JOB = "artifact-mcmc-power-v34-agent-trajectory-rerun-20260917"
TASKS = [
    "bn-fit-modify",
    "build-pmars",
    "build-pov-ray",
    "caffe-cifar-10",
    "compile-compcert",
    "count-dataset-tokens",
    "large-scale-text-editing",
    "largest-eigenval",
    "llm-inference-batching-scheduler",
    "polyglot-c-py",
    "portfolio-optimization",
    "rstan-to-pystan",
    "sparql-university",
    "vulnerable-secret",
]


def build_config():
    config = build_pilot_config().model_dump(mode="json")
    config.update(job_name=JOB, n_concurrent_trials=8, tasks=[], n_attempts=1)
    agent = config["agents"][0]
    agent.update(
        name="v34-agent-trajectory-power-review",
        import_path=(
            "power_agent.factorial_artifact_mcmc_power:AgentTrajectoryPowerReview"
        ),
        n_concurrent=8,
        concurrency_group="v34-agent-trajectory-rerun-gpu03",
    )
    agent["kwargs"].update(
        temperature=1.0,
        incumbent_temperature=1.0,
        proposal_temperature=0.25,
        token_block_mode=False,
        trajectory_score_mode="turn_mean",
        length_normalize_scores=False,
        block_size=4,
        block_num=None,
        mcmc_steps=10,
        fixed_alpha=4,
        sampling_seed=20260923,
        sampling_budget_sec=10800,
        sampling_boundary_reserve_sec=900,
        defer_mcmc_while_busy=True,
        recent_cut_probability=0,
        repetition_penalty=0,
        completed_candidate_limit=8,
        final_candidate_selection=True,
        review_candidate_limit=4,
        completion_repair_rounds=0,
        proposal_timeout_sec=300,
        proposal_budget_fraction=0.35,
    )
    config["datasets"][0]["task_names"] = TASKS
    return JobConfig.model_validate(config)


async def run():
    config = build_config()
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path
    )
    job = await Job.create(config)
    print({
        "job": JOB,
        "planned_trials": len(job),
        "concurrent_trials": config.n_concurrent_trials,
        "incumbent_temperature": 1.0,
        "proposal_temperature": 0.25,
        "score": "behavior-corrected turn-mean tilt",
        "terminal_selection": "generic task-contract review",
        "proposal_budget_fraction": 0.35,
        "block_num": None,
    }, flush=True)
    if len(job) != len(TASKS):
        raise RuntimeError(f"Expected {len(TASKS)} trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    asyncio.run(run())
