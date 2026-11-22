"""Rerun v45 trials affected by live-process checkpoint blocking."""

import argparse
import asyncio
import json

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v44_exact_token_full import build_config as build_v44


AFFECTED_TASKS = [
    "bn-fit-modify",
    "build-cython-ext",
    "build-pov-ray",
    "caffe-cifar-10",
    "cancel-async-tasks",
    "chess-best-move",
    "compile-compcert",
    "configure-git-webserver",
    "count-dataset-tokens",
    "db-wal-recovery",
    "dna-assembly",
    "extract-moves-from-video",
    "git-multibranch",
    "gpt2-codegolf",
    "hf-model-inference",
    "install-windows-3.11",
    "kv-store-grpc",
    "llm-inference-batching-scheduler",
    "mailman",
    "make-doom-for-mips",
    "make-mips-interpreter",
    "mcmc-sampling-stan",
    "model-extraction-relu-logits",
    "mteb-leaderboard",
    "mteb-retrieve",
    "nginx-request-logging",
    "path-tracing",
    "path-tracing-reverse",
    "protein-assembly",
    "pypi-server",
    "pytorch-model-cli",
    "qemu-alpine-ssh",
    "qemu-startup",
    "query-optimize",
    "raman-fitting",
    "regex-chess",
    "reshard-c4-data",
    "rstan-to-pystan",
    "sam-cell-seg",
    "sanitize-git-repo",
    "schemelike-metacircular-eval",
    "sqlite-with-gcov",
    "torch-pipeline-parallelism",
    "torch-tensor-parallelism",
    "train-fasttext",
    "video-processing",
    "vulnerable-secret",
]

SHARDS = (
    ("local-gpu03", "http://127.0.0.1:8000/v1", 12),
    ("local-gpu47", "http://127.0.0.1:18600/v1", 11),
    ("remote-146", "http://109.22.128.146:18600/v1", 12),
    ("remote-159", "http://109.22.128.159:18600/v1", 12),
)


def shard_tasks(shard: int) -> list[str]:
    start = sum(item[2] for item in SHARDS[:shard])
    return AFFECTED_TASKS[start:start + SHARDS[shard][2]]


def build_config(shard: int) -> JobConfig:
    if not 0 <= shard < len(SHARDS):
        raise ValueError(f"shard must be in [0, {len(SHARDS)})")
    tag, endpoint, concurrency = SHARDS[shard]
    raw = build_v44().model_dump(mode="json")
    raw.update(
        job_name=f"exact-token-trajectory-v46-live-resume-{tag}-20260920",
        n_concurrent_trials=concurrency,
        tasks=[],
        n_attempts=1,
    )
    raw["datasets"][0]["task_names"] = shard_tasks(shard)
    agent = raw["agents"][0]
    agent.update(
        name="v46-live-incumbent-exact-token-mh",
        n_concurrent=concurrency,
        concurrency_group=f"v46-{tag}",
    )
    agent["kwargs"].update(
        api_base=endpoint,
        sampling_seed=20260946,
        proposal_budget_fraction=None,
        defer_mcmc_while_busy=True,
        require_restorable_turns=False,
    )
    if tag.startswith("remote-"):
        agent["kwargs"]["llm_kwargs"]["native_generated_token_query"] = False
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
        "reason": "rerun live-process-blocked and unfinished v45 trials",
        "shard": shard,
        "tag": tag,
        "endpoint": endpoint,
        "planned_trials": len(job),
        "concurrent_trials": config.n_concurrent_trials,
        "task_names": config.datasets[0].task_names,
        "busy_policy": "continue live incumbent and defer MCMC",
        "cut_space": "uniform over restorable policy-token positions",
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
