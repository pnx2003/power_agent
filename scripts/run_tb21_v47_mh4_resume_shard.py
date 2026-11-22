"""Run all 89 TB2.1 tasks with four MH transitions per reached block."""

import argparse
import asyncio
import json

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v44_exact_token_full import build_config as build_v44


SHARDS = (
    ("local-gpu03", "http://127.0.0.1:8000/v1", 45),
    ("local-gpu47", "http://127.0.0.1:18600/v1", 44),
)
CONCURRENCY = 3


def shard_tasks(shard: int) -> list[str]:
    tasks = list(build_v44().datasets[0].task_names)
    start = sum(item[2] for item in SHARDS[:shard])
    return tasks[start:start + SHARDS[shard][2]]


def build_config(shard: int) -> JobConfig:
    if not 0 <= shard < len(SHARDS):
        raise ValueError(f"shard must be in [0, {len(SHARDS)})")
    tag, endpoint, _ = SHARDS[shard]
    raw = build_v44().model_dump(mode="json")
    raw["job_name"] = f"exact-token-trajectory-v47-mh4-full-{tag}-20260920"
    raw["n_concurrent_trials"] = CONCURRENCY
    raw["tasks"] = []
    raw["n_attempts"] = 1
    raw["datasets"][0]["task_names"] = shard_tasks(shard)
    raw["environment"]["kwargs"]["package_setup_timeout_sec"] = 1800
    agent = raw["agents"][0]
    agent.update(
        name="v47-live-incumbent-exact-token-mh4",
        n_concurrent=CONCURRENCY,
        concurrency_group=f"v47-mh4-{tag}",
    )
    agent["kwargs"].update(
        api_base=endpoint,
        mcmc_steps=4,
        sampling_seed=20260947,
        proposal_budget_fraction=None,
        defer_mcmc_while_busy=True,
        require_restorable_turns=False,
    )
    return JobConfig.model_validate(raw)


async def run(shard: int) -> None:
    config = build_config(shard)
    tag, endpoint, expected = SHARDS[shard]
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path
    )
    job = await Job.create(config)
    print(json.dumps({
        "job": config.job_name,
        "implementation_version": "2026.09.20.7",
        "shard": shard,
        "tag": tag,
        "endpoint": endpoint,
        "planned_trials": len(job),
        "concurrent_trials": CONCURRENCY,
        "task_names": shard_tasks(shard),
        "mcmc_steps_per_reached_block": 4,
        "sampling_budget_sec": config.agents[0].kwargs["sampling_budget_sec"],
        "package_setup_timeout_sec": 1800,
        "comparison": "full 89-task sampling-4 experiment with independent seed",
    }), flush=True)
    if len(job) != expected:
        raise RuntimeError(f"Expected {expected} trials in {tag}, resolved {len(job)}")
    await job.run()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(run(args.shard))
