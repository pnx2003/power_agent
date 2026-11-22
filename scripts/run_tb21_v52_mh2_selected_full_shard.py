"""Run all 89 TB2.1 tasks with two MH transitions and terminal preservation."""

import argparse
import asyncio
import json

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v44_exact_token_full import build_config as build_v44


SHARDS = (
    ("local", "http://127.0.0.1:8000/v1", 45),
    ("remote-147", "http://109.22.128.147:18600/v1", 44),
)
CONCURRENCY = 16
SESSION_CREATE_LOCK = "/tmp/agentbay-session-create-v52.lock"
PER_TURN_MAX_TOKENS = 131_072
MODEL_CONTEXT_TOKENS = 262_144


def all_tasks() -> list[str]:
    return list(build_v44().datasets[0].task_names)


def shard_tasks(shard: int) -> list[str]:
    tasks = all_tasks()
    start = sum(item[2] for item in SHARDS[:shard])
    return tasks[start:start + SHARDS[shard][2]]


def build_config(shard: int) -> JobConfig:
    if not 0 <= shard < len(SHARDS):
        raise ValueError(f"shard must be in [0, {len(SHARDS)})")
    tag, endpoint, _ = SHARDS[shard]
    raw = build_v44().model_dump(mode="json")
    raw.update(
        job_name=f"exact-token-trajectory-v52-mh2-selected-full-{tag}-20260921",
        n_concurrent_trials=CONCURRENCY,
        tasks=[],
        n_attempts=1,
    )
    raw["datasets"][0]["task_names"] = shard_tasks(shard)
    raw["environment"]["kwargs"].update(
        package_setup_timeout_sec=1800,
        session_create_serialize=True,
        session_create_min_interval_sec=2,
        session_create_lock_path=SESSION_CREATE_LOCK,
        session_create_failure_cooldown_sec=90,
        session_create_max_attempts=120,
        session_create_retry_base_sec=10,
        session_create_retry_max_sec=120,
    )
    agent = raw["agents"][0]
    agent.update(
        name="v52-exact-token-mh2-terminal-selected",
        n_concurrent=CONCURRENCY,
        concurrency_group=f"v52-{tag}",
    )
    agent["kwargs"].update(
        api_base=endpoint,
        sampling_seed=20260952,
        mcmc_steps=2,
        proposal_budget_fraction=None,
        defer_mcmc_while_busy=True,
        require_restorable_turns=False,
        final_candidate_selection=True,
    )
    agent["kwargs"]["llm_kwargs"].update(
        max_tokens=PER_TURN_MAX_TOKENS,
        max_input_tokens=MODEL_CONTEXT_TOKENS,
    )
    if tag.startswith("remote-"):
        agent["kwargs"]["llm_kwargs"]["native_generated_token_query"] = False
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
        "mcmc_steps_per_reached_block": 2,
        "sampling_seed": 20260952,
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
