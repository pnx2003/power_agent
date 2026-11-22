"""Run all 89 TB2.1 tasks with four MH transitions and terminal preservation."""

import argparse
import asyncio
import json

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v52_mh2_selected_full_shard import (
    CONCURRENCY,
    MODEL_CONTEXT_TOKENS,
    PER_TURN_MAX_TOKENS,
    SHARDS,
    build_config as build_v52,
    shard_tasks,
)


def build_config(shard: int) -> JobConfig:
    tag, _, _ = SHARDS[shard]
    raw = build_v52(shard).model_dump(mode="json")
    raw["job_name"] = f"exact-token-trajectory-v53-mh4-selected-full-{tag}-20260922"
    agent = raw["agents"][0]
    agent.update(
        name="v53-exact-token-mh4-terminal-selected",
        concurrency_group=f"v53-{tag}",
    )
    agent["kwargs"].update(
        sampling_seed=20260953,
        mcmc_steps=4,
        final_candidate_selection=True,
    )
    return JobConfig.model_validate(raw)


async def run(shard: int) -> None:
    config = build_config(shard)
    tag, endpoint, expected = SHARDS[shard]
    tasks = shard_tasks(shard)
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path
    )
    job = await Job.create(config)
    print(json.dumps({
        "job": config.job_name,
        "implementation_version": "2026.09.21.4",
        "tag": tag,
        "endpoint": endpoint,
        "planned_trials": len(job),
        "concurrency_limit": CONCURRENCY,
        "mcmc_steps_per_reached_block": 4,
        "sampling_seed": 20260953,
        "per_turn_max_tokens": PER_TURN_MAX_TOKENS,
        "model_context_tokens": MODEL_CONTEXT_TOKENS,
        "terminal_candidates_archived": True,
        "final_selection": "generic_visible_evidence_selector",
        "task_names": tasks,
    }), flush=True)
    if len(job) != expected:
        raise RuntimeError(f"Expected {expected} trials in {tag}, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.shard))
