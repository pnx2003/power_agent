"""Full TB2.1 exact-token MH with a larger sampler budget and prefix-cache reporting."""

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
# None removes the sampler's internal wall-clock cutoff. The Harbor watchdog
# remains finite so a dead AgentBay session cannot occupy the queue forever.
SAMPLING_BUDGET_SEC = None
OUTER_AGENT_TIMEOUT_SEC = 172_800
CONCURRENCY = 16


def build_config(shard: int) -> JobConfig:
    if not 0 <= shard < len(SHARDS):
        raise ValueError(f"shard must be in [0, {len(SHARDS)})")
    tag, endpoint, expected = SHARDS[shard]
    raw = build_v44().model_dump(mode="json")
    all_tasks = list(raw["datasets"][0]["task_names"])
    start = sum(item[2] for item in SHARDS[:shard])
    raw.update(
        job_name=f"exact-token-trajectory-v57-mh4-long-cache-{tag}-20260922",
        n_concurrent_trials=CONCURRENCY, tasks=[], n_attempts=1,
    )
    raw["datasets"][0]["task_names"] = all_tasks[start:start + expected]
    agent = raw["agents"][0]
    agent.update(
        name="v57-exact-token-mh4-long-cache",
        n_concurrent=CONCURRENCY,
        concurrency_group=f"v57-{tag}",
        override_timeout_sec=OUTER_AGENT_TIMEOUT_SEC,
    )
    agent["kwargs"].update(
        api_base=endpoint,
        sampling_seed=20260957,
        mcmc_steps=4,
        sampling_budget_sec=SAMPLING_BUDGET_SEC,
        sampling_boundary_reserve_sec=0,
        proposal_timeout_sec=None,
        proposal_budget_fraction=None,
        defer_mcmc_while_busy=True,
        final_candidate_selection=False,
    )
    if tag.startswith("remote-"):
        agent["kwargs"]["llm_kwargs"]["native_generated_token_query"] = False
    # Preserve the normal 89-task dataset from v44.
    return JobConfig.model_validate(raw)


async def run(shard: int) -> None:
    tag, endpoint, expected = SHARDS[shard]
    config = build_config(shard)
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path
    )
    job = await Job.create(config)
    kwargs = config.agents[0].kwargs
    print(json.dumps({
        "job": config.job_name,
        "tag": tag,
        "endpoint": endpoint,
        "planned_trials": len(job),
        "mcmc_steps": kwargs["mcmc_steps"],
        "sampling_budget_sec": kwargs["sampling_budget_sec"],
        "proposal_timeout_sec": kwargs["proposal_timeout_sec"],
        "proposal_budget_fraction": kwargs["proposal_budget_fraction"],
        "outer_agent_timeout_sec": config.agents[0].override_timeout_sec,
        "prefix_cache": "SGLang radix cache; cache hits reported when server uses --enable-cache-report",
        "implementation_version": "2026.09.22.4",
    }), flush=True)
    if len(job) != expected:
        raise RuntimeError(f"Expected {expected} TB2.1 trials, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    asyncio.run(run(args.shard))
