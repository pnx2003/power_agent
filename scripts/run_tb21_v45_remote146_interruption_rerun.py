"""Rerun only shard-2 tasks whose proposals failed during the model outage."""

import asyncio
import json

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v45_distributed_shard import build_config as build_shard


AFFECTED_TASKS = [
    "fix-ocaml-gc",
    "gpt2-codegolf",
    "hf-model-inference",
    "largest-eigenval",
    "llm-inference-batching-scheduler",
    "mailman",
    "make-doom-for-mips",
    "merge-diff-arc-agi-task",
    "model-extraction-relu-logits",
    "mteb-retrieve",
    "overfull-hbox",
    "path-tracing",
]


def build_config() -> JobConfig:
    raw = build_shard(2, "r2-interruption-rerun").model_dump(mode="json")
    raw["job_name"] = (
        "exact-token-trajectory-v45-terminal-mh-remote-146-"
        "20260920-r2-interruption-rerun"
    )
    raw["datasets"][0]["task_names"] = AFFECTED_TASKS
    raw["n_concurrent_trials"] = len(AFFECTED_TASKS)
    raw["agents"][0]["n_concurrent"] = len(AFFECTED_TASKS)
    raw["agents"][0]["concurrency_group"] = "v45-remote-146-interruption-rerun"
    return JobConfig.model_validate(raw)


async def run() -> None:
    config = build_config()
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path
    )
    job = await Job.create(config)
    print(json.dumps({
        "job": config.job_name,
        "endpoint": config.agents[0].kwargs["api_base"],
        "planned_trials": len(job),
        "concurrent_trials": config.n_concurrent_trials,
        "task_names": config.datasets[0].task_names,
        "reason": "proposal requests failed during remote model outage",
        "base_logprob_compatibility": "temperature_1_rescore_only",
    }), flush=True)
    if len(job) != len(AFFECTED_TASKS):
        raise RuntimeError(
            f"Expected {len(AFFECTED_TASKS)} affected trials, resolved {len(job)}"
        )
    await job.run()


if __name__ == "__main__":
    asyncio.run(run())
