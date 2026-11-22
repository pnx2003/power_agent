"""Run one endpoint shard of the terminal-block-correct exact-token experiment."""

import argparse
import asyncio
import json

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v44_exact_token_full import build_config as build_v44


SHARDS = (
    ("local-gpu03", "http://127.0.0.1:8000/v1", 15),
    ("local-gpu47", "http://127.0.0.1:18600/v1", 15),
    ("remote-146", "http://109.22.128.146:18600/v1", 30),
    ("remote-159", "http://109.22.128.159:18600/v1", 29),
)


def shard_task_names(shard: int) -> list[str]:
    all_tasks = list(build_v44().datasets[0].task_names)
    start = sum(item[2] for item in SHARDS[:shard])
    count = SHARDS[shard][2]
    return all_tasks[start:start + count]


def build_config(shard: int, run_suffix: str | None = None) -> JobConfig:
    if not 0 <= shard < len(SHARDS):
        raise ValueError(f"shard must be in [0, {len(SHARDS)})")
    tag, endpoint, concurrency = SHARDS[shard]
    raw = build_v44().model_dump(mode="json")
    if run_suffix is None:
        run_suffix = "r1" if tag.startswith("remote-") else ""
    recovery_suffix = f"-{run_suffix}" if run_suffix else ""
    raw.update(
        job_name=(
            f"exact-token-trajectory-v45-terminal-mh-{tag}-20260920"
            f"{recovery_suffix}"
        ),
        n_concurrent_trials=concurrency,
        tasks=[],
        n_attempts=1,
    )
    raw["datasets"][0]["task_names"] = shard_task_names(shard)
    agent = raw["agents"][0]
    agent.update(
        name="v45-exact-token-terminal-block-mh",
        n_concurrent=concurrency,
        concurrency_group=f"v45-{tag}",
    )
    agent["kwargs"].update(
        api_base=endpoint,
        sampling_seed=20260945,
        proposal_budget_fraction=None,
    )
    # The remote stock SGLang build cannot safely mix token-id logprob queries
    # with ordinary prefill scoring in one batch. Use rescore-only mode there.
    if tag.startswith("remote-"):
        agent["kwargs"]["llm_kwargs"]["native_generated_token_query"] = False
    return JobConfig.model_validate(raw)


async def run(shard: int, run_suffix: str | None = None) -> None:
    config = build_config(shard, run_suffix)
    tag, endpoint, expected = SHARDS[shard]
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path
    )
    job = await Job.create(config)
    print(json.dumps({
        "job": config.job_name,
        "implementation_version": "2026.09.20.6",
        "shard": shard,
        "tag": tag,
        "endpoint": endpoint,
        "planned_trials": len(job),
        "concurrent_trials": config.n_concurrent_trials,
        "task_names": config.datasets[0].task_names,
        "terminal_block_mcmc": "complete_all_configured_transitions_before_exit",
        "mcmc_steps_per_reached_block": config.agents[0].kwargs["mcmc_steps"],
        "base_logprob_compatibility": (
            "temperature_1_rescore_only"
            if tag.startswith("remote-")
            else "native_generated_token_query"
        ),
    }), flush=True)
    if len(job) != expected:
        raise RuntimeError(f"Expected {expected} trials in {tag}, resolved {len(job)}")
    await job.run()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--run-suffix")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(run(args.shard, args.run_suffix))
