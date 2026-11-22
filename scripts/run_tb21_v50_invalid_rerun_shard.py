"""Rerun sampling-2 trials invalidated by sampler or trial infrastructure errors."""

import argparse
import asyncio
import json
from pathlib import Path

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v44_exact_token_full import build_config as build_v44


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "jobs/exact-token-trajectory-v50-valid-merged-20260921/MERGE_MANIFEST.json"
SHARDS = (
    ("local", "http://127.0.0.1:8000/v1"),
    ("remote-147", "http://109.22.128.147:18600/v1"),
)
CONCURRENCY = 16


def rerun_tasks() -> list[str]:
    rows = json.loads(MANIFEST.read_text())["rerun_tasks"]
    return [row["task"] for row in rows]


def shard_tasks(shard: int) -> list[str]:
    tasks = rerun_tasks()
    midpoint = (len(tasks) + 1) // 2
    return tasks[:midpoint] if shard == 0 else tasks[midpoint:]


def build_config(shard: int) -> JobConfig:
    if not 0 <= shard < len(SHARDS):
        raise ValueError(f"shard must be in [0, {len(SHARDS)})")
    tag, endpoint = SHARDS[shard]
    raw = build_v44().model_dump(mode="json")
    raw.update(
        job_name=f"exact-token-trajectory-v50-invalid-rerun-{tag}-20260921",
        n_concurrent_trials=CONCURRENCY,
        tasks=[],
        n_attempts=1,
    )
    raw["datasets"][0]["task_names"] = shard_tasks(shard)
    environment = raw["environment"]["kwargs"]
    environment.update(
        package_setup_timeout_sec=1800,
        session_create_serialize=True,
        session_create_min_interval_sec=2,
        session_create_lock_path="/tmp/agentbay-session-create-v50.lock",
        session_create_failure_cooldown_sec=90,
        session_create_max_attempts=120,
        session_create_retry_base_sec=10,
        session_create_retry_max_sec=120,
    )
    agent = raw["agents"][0]
    agent.update(
        name="v50-fixed-exact-token-mh2",
        n_concurrent=CONCURRENCY,
        concurrency_group=f"v50-{tag}",
    )
    agent["kwargs"].update(
        api_base=endpoint,
        sampling_seed=20260950,
        mcmc_steps=2,
        proposal_budget_fraction=None,
        defer_mcmc_while_busy=True,
        require_restorable_turns=False,
    )
    if tag.startswith("remote-"):
        agent["kwargs"]["llm_kwargs"]["native_generated_token_query"] = False
    return JobConfig.model_validate(raw)


async def run(shard: int) -> None:
    config = build_config(shard)
    tag, endpoint = SHARDS[shard]
    tasks = shard_tasks(shard)
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path
    )
    job = await Job.create(config)
    print(json.dumps({
        "job": config.job_name,
        "implementation_version": "2026.09.21.1",
        "tag": tag,
        "endpoint": endpoint,
        "planned_trials": len(job),
        "concurrency_limit": CONCURRENCY,
        "task_names": tasks,
        "mcmc_steps_per_reached_block": 2,
        "session_creation": "globally serialized across both runners",
    }), flush=True)
    if len(job) != len(tasks):
        raise RuntimeError(f"Expected {len(tasks)} trials in {tag}, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.shard))
