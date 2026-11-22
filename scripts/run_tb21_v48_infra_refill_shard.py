"""Refill the 44 sampling-2 tasks without an infrastructure-valid result."""

import argparse
import asyncio
import json
from pathlib import Path

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v44_exact_token_full import build_config as build_v44


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "jobs/exact-token-trajectory-v45-valid-merged-42-20260920/MERGE_MANIFEST.json"
CONCURRENCY = 3
SHARDS = (
    ("local-gpu03", "http://127.0.0.1:8000/v1", 22),
    ("local-gpu47", "http://127.0.0.1:18600/v1", 22),
)


def refill_tasks() -> list[str]:
    return json.loads(MANIFEST.read_text())["rerun_tasks"]


def shard_tasks(shard: int) -> list[str]:
    tasks = refill_tasks()
    start = sum(item[2] for item in SHARDS[:shard])
    return tasks[start:start + SHARDS[shard][2]]


def build_config(shard: int) -> JobConfig:
    if not 0 <= shard < len(SHARDS):
        raise ValueError(f"shard must be in [0, {len(SHARDS)})")
    tag, endpoint, _ = SHARDS[shard]
    raw = build_v44().model_dump(mode="json")
    raw.update(
        job_name=f"exact-token-trajectory-v48-infra-refill-{tag}-20260920",
        n_concurrent_trials=CONCURRENCY,
        tasks=[],
        n_attempts=1,
    )
    raw["datasets"][0]["task_names"] = shard_tasks(shard)
    raw["environment"]["kwargs"]["package_setup_timeout_sec"] = 1800
    agent = raw["agents"][0]
    agent.update(
        name="v48-live-incumbent-exact-token-mh2",
        n_concurrent=CONCURRENCY,
        concurrency_group=f"v48-{tag}",
    )
    agent["kwargs"].update(
        api_base=endpoint,
        sampling_seed=20260948,
        mcmc_steps=2,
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
        "mcmc_steps_per_reached_block": 2,
        "package_setup_timeout_sec": 1800,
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
