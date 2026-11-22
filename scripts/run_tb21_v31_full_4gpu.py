"""Run the v31 evidence-adjudicated trajectory MCMC on all TB2.1 tasks."""

import asyncio
import copy
import json
from pathlib import Path

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig


ROOT = Path(__file__).resolve().parents[1]
JOB = "artifact-mcmc-power-v31-full-4gpu-20260915"


def build_config():
    full = json.loads((ROOT / "configs/artifact_mcmc_v26_full_8gpu.json").read_text())
    factorial = json.loads(
        (ROOT / "configs/artifact_mcmc_v29_factorial_8gpu.json").read_text()
    )
    template = next(
        agent for agent in factorial["agents"] if agent["name"] == "v29-mcmc_review"
    )
    agent = copy.deepcopy(template)
    agent.update(
        name="v31-mcmc-evidence-adjudicated",
        import_path=(
            "power_agent.factorial_artifact_mcmc_power:"
            "TrajectoryMCMCEvidenceAdjudicated"
        ),
        n_concurrent=12,
        concurrency_group="v31-full-4gpu",
        override_timeout_sec=11400,
    )
    agent["kwargs"].update(
        sampling_seed=20260921,
        sampling_budget_sec=10800,
        sampling_boundary_reserve_sec=2400,
        review_timeout_sec=300,
        completion_repair_budget_sec=2400,
    )

    full.update(
        job_name=JOB,
        n_concurrent_trials=12,
        agents=[agent],
        tasks=[],
        n_attempts=1,
    )
    return JobConfig.model_validate(full)


async def run():
    config = build_config()
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path
    )
    job = await Job.create(config)
    print(
        json.dumps(
            {
                "job": JOB,
                "planned_trials": len(job),
                "concurrent_trials": config.n_concurrent_trials,
                "sampling_seed": 20260921,
                "version": "2026.09.15.3",
                "gpus": [0, 1, 2, 3],
                "candidate_identity": "implementation_action_fingerprint",
                "unresolved_policy": "second_needs_work_branches_before_first_material_write",
                "selection": "contract_grounded_evidence_adjudication",
            }
        ),
        flush=True,
    )
    if len(job) != 89:
        raise RuntimeError(f"Expected 89 TB2.1 trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    asyncio.run(run())
