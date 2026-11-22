"""Recover interrupted local trials and run never-started trials on remote 147."""

import argparse
import asyncio
import json

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v44_exact_token_full import build_config as build_v44


SHARDS = (
    (
        "local-gpu03",
        "http://127.0.0.1:8000/v1",
        ["chess-best-move", "install-windows-3.11", "make-mips-interpreter"],
    ),
    (
        "local-gpu47",
        "http://127.0.0.1:18600/v1",
        ["model-extraction-relu-logits", "regex-chess", "sam-cell-seg"],
    ),
    (
        "remote-147",
        "http://109.22.128.147:18600/v1",
        [
            "build-cython-ext",
            "build-pov-ray",
            "query-optimize",
            "reshard-c4-data",
            "sqlite-with-gcov",
            "torch-tensor-parallelism",
        ],
    ),
)


def build_config(shard: int) -> JobConfig:
    if not 0 <= shard < len(SHARDS):
        raise ValueError(f"shard must be in [0, {len(SHARDS)})")
    tag, endpoint, tasks = SHARDS[shard]
    concurrency = len(tasks)
    raw = build_v44().model_dump(mode="json")
    raw.update(
        job_name=f"exact-token-trajectory-v49-recovery-{tag}-20260921",
        n_concurrent_trials=concurrency,
        tasks=[],
        n_attempts=1,
    )
    raw["datasets"][0]["task_names"] = tasks
    raw["environment"]["kwargs"]["package_setup_timeout_sec"] = 1800
    agent = raw["agents"][0]
    agent.update(
        name="v49-recovery-exact-token-mh2",
        n_concurrent=concurrency,
        concurrency_group=f"v49-{tag}",
    )
    agent["kwargs"].update(
        api_base=endpoint,
        sampling_seed=20260948,
        mcmc_steps=2,
        proposal_budget_fraction=None,
        defer_mcmc_while_busy=True,
        require_restorable_turns=False,
    )
    if tag == "remote-147":
        # Avoid the SGLang input-logprob path that previously crashed remote
        # servers; generated trajectories are scored through explicit queries.
        agent["kwargs"]["llm_kwargs"]["native_generated_token_query"] = False
    return JobConfig.model_validate(raw)


async def run(shard: int) -> None:
    config = build_config(shard)
    tag, endpoint, tasks = SHARDS[shard]
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path
    )
    job = await Job.create(config)
    print(json.dumps({
        "job": config.job_name,
        "implementation_version": "2026.09.20.7",
        "tag": tag,
        "endpoint": endpoint,
        "planned_trials": len(job),
        "concurrent_trials": len(tasks),
        "task_names": tasks,
        "mcmc_steps_per_reached_block": 2,
    }), flush=True)
    if len(job) != len(tasks):
        raise RuntimeError(f"Expected {len(tasks)} trials in {tag}, resolved {len(job)}")
    await job.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.shard))
