"""Run selector-affected and unfinished tasks with the exact MH incumbent output."""

import argparse
import asyncio
import json
from pathlib import Path

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v52_mh2_selected_full_shard import SHARDS
from scripts.run_tb21_v54_live_mh4 import build_config as build_v54


ROOT = Path("/cpfs01/pnx/power_agent")
MANIFEST = ROOT / "logs/tb21_v55_no_selector_manifest.json"
CONCURRENCY = 16


def rerun_tasks() -> list[str]:
    rows = json.loads(MANIFEST.read_text())["tasks"]
    return [row["task"] for row in rows if row["rerun"]]


def build_config(shard: int) -> JobConfig:
    raw = build_v54(shard).model_dump(mode="json")
    tag, endpoint, _ = SHARDS[shard]
    tasks = rerun_tasks()[shard::2]
    raw.update(
        job_name=f"exact-token-trajectory-v55-mh4-no-selector-{tag}-20260922",
        n_concurrent_trials=CONCURRENCY,
    )
    raw["datasets"][0]["task_names"] = tasks
    agent = raw["agents"][0]
    agent.update(
        name="v55-exact-token-mh4-no-selector",
        n_concurrent=CONCURRENCY,
        concurrency_group=f"v55-{tag}",
    )
    agent["kwargs"].update(
        api_base=endpoint,
        sampling_seed=20260953,
        mcmc_steps=4,
        final_candidate_selection=False,
        defer_mcmc_while_busy=False,
    )
    return JobConfig.model_validate(raw)


async def run(shard: int) -> None:
    config = build_config(shard)
    tag, endpoint, _ = SHARDS[shard]
    EnvironmentFactory.run_preflight(
        type=config.environment.type,
        import_path=config.environment.import_path,
    )
    job = await Job.create(config)
    print(json.dumps({
        "job": config.job_name,
        "implementation_version": "2026.09.22.2",
        "tag": tag,
        "endpoint": endpoint,
        "planned_trials": len(job),
        "mcmc_steps": 4,
        "sampling_seed": 20260953,
        "final_candidate_selection": False,
        "final_output_method": "retained_mh_incumbent",
        "task_names": config.datasets[0].task_names,
    }), flush=True)
    await job.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    asyncio.run(run(args.shard))
