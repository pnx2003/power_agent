#!/usr/bin/env python3
"""Keep valid v6 results and rerun regressions, errors, and unfinished tasks."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from run_automationbench_power import read_json, save_aggregate, write_json


ROOT = Path(__file__).resolve().parents[1]
OLD = Path("/cpfs01/pnx/automationbench-runs/power-mh-qwen36-1024-unbounded-v6-remote145-affected-20260926")
OUTPUT = Path("/cpfs01/pnx/automationbench-runs/power-mh-qwen36-1024-v7-no-extra-cap-20260926")
BASELINE = Path("/cpfs01/pnx/automationbench-runs/matched-null-v4-20260924/baseline/public-scored-600.json")
ENDPOINTS = ("109.22.128.145", "109.22.128.160")


def prepare_plan() -> tuple[list[dict], list[str]]:
    planned = [item["name"] for item in read_json(OLD / "expanded-rerun-plan.json")["tasks"]]
    previous = {
        item["name"]: item
        for path in (OLD / "power-scored.json", OLD / "remote160-expansion/power-scored.json")
        for item in read_json(path)["tasks"]
    }
    baseline = {item["name"]: item for item in read_json(BASELINE)["tasks"]}
    kept = [previous[name] for name in planned
            if name in previous and previous[name]["status"] == "success"
            and previous[name]["score"] >= baseline[name]["score"] - 1e-9]
    affected = [name for name in planned if name in previous and name not in {item["name"] for item in kept}]
    unfinished = [name for name in planned if name not in previous]
    rerun = affected + unfinished
    write_json(OUTPUT / "rerun-plan.json", {
        "previous_run": str(OLD), "total_tasks": len(planned),
        "kept": [item["name"] for item in kept],
        "affected": affected, "unfinished": unfinished,
        "rerun": rerun,
        "setting": {"block_size": 1024, "block_count": None,
                    "mcmc_steps": 4, "alpha": 2,
                    "proposal_temperature": 0.5, "max_output_tokens_per_turn": 80000,
                    "task_timeout_seconds": 0},
    })
    return kept, rerun


def run_partition(host: str, names: list[str]) -> subprocess.Popen:
    folder = OUTPUT / f"remote-{host.rsplit('.', 1)[-1]}"
    command = [sys.executable, "-u", str(ROOT / "scripts/run_automationbench_power.py"),
               "--api-base", f"http://{host}:18600/v1", "--output-dir", str(folder),
               "--max-concurrent", "8", "--block-size", "1024", "--block-count", "0",
               "--mcmc-steps", "4", "--alpha", "2", "--proposal-temperature", "0.5",
               "--max-steps", "50", "--max-output-tokens", "80000",
               "--task-timeout-seconds", "0", "--task-names", ",".join(names)]
    log = (OUTPUT / f"remote-{host.rsplit('.', 1)[-1]}.log").open("a", encoding="utf-8")
    return subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)


def main() -> None:
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        os.environ.pop(key, None)
    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    kept, rerun = prepare_plan()
    partitions = [rerun[index::len(ENDPOINTS)] for index in range(len(ENDPOINTS))]
    print(f"Keeping {len(kept)} v6 results; rerunning {len(rerun)} tasks on {ENDPOINTS}", flush=True)
    children = [run_partition(host, names) for host, names in zip(ENDPOINTS, partitions, strict=True)]
    write_json(OUTPUT / "runner-pids.json", {host: child.pid for host, child in zip(ENDPOINTS, children, strict=True)})
    exit_codes = [child.wait() for child in children]
    print(f"Runner exit codes: {exit_codes}", flush=True)
    results = list(kept)
    for host in ENDPOINTS:
        result_file = OUTPUT / f"remote-{host.rsplit('.', 1)[-1]}" / "power-scored.json"
        if result_file.is_file():
            results.extend(read_json(result_file)["tasks"])
    metadata = dict(read_json(OLD / "manifest.json"))
    metadata["total_tasks"] = 154
    metadata["source_v6"] = str(OLD)
    metadata["rerun_partitions"] = {host: len(names) for host, names in zip(ENDPOINTS, partitions, strict=True)}
    save_aggregate(OUTPUT / "power-scored.json", results=results, metadata=metadata)
    write_json(OUTPUT / "manifest.json", metadata)
    print(f"Merged {len(results)} results into {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
