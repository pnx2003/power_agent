#!/usr/bin/env python3
"""Run a timestamped Harbor job without overwriting raw trials."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DEFAULT = Path("/cpfs01/pnx/terminal-bench-2-1")
HARBOR_DEFAULT = Path("/cpfs01/pnx/miniconda3/envs/tb2.1/bin/harbor")


def git_hash(directory: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=directory, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def endpoint_model(api_base: str) -> str:
    with urllib.request.urlopen(api_base.rstrip("/") + "/models", timeout=20) as response:
        payload = json.load(response)
    return str(payload["data"][0]["id"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "baseline.yaml")
    parser.add_argument("--benchmark-root", type=Path, default=BENCHMARK_DEFAULT)
    parser.add_argument("--harbor", type=Path, default=HARBOR_DEFAULT)
    parser.add_argument("--job-name")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--attempts", type=int)
    parser.add_argument("--task", action="append", dest="tasks")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.temperature is not None:
        config["agents"][0]["kwargs"]["temperature"] = args.temperature
    if args.attempts is not None:
        if args.attempts < 1:
            raise SystemExit("--attempts must be positive")
        config["n_attempts"] = args.attempts
    if args.tasks:
        configured = set(config["datasets"][0].get("task_names") or [])
        unknown = sorted(set(args.tasks) - configured)
        if unknown:
            raise SystemExit(f"tasks are not in the configured split: {unknown}")
        config["datasets"][0]["task_names"] = list(dict.fromkeys(args.tasks))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    job_name = args.job_name or f"{config['job_name']}-{stamp}"
    if (args.benchmark_root / "jobs" / job_name).exists():
        raise SystemExit(f"refusing to overwrite existing raw job: {job_name}")
    agent = config["agents"][0]
    api_base = agent["kwargs"]["api_base"]
    local_base = api_base.replace("109.22.115.83", "127.0.0.1")
    model = endpoint_model(local_base)
    if model != agent["model_name"].removeprefix("openai/"):
        raise SystemExit(f"endpoint model mismatch: expected {agent['model_name']}, got {model}")
    if not args.dry_run:
        for name in ("AGENTBAY_API_KEY", "OPENAI_API_KEY"):
            if not os.environ.get(name):
                raise SystemExit(f"{name} is required; source benchmark pnx/.env first")

    tasks = config["datasets"][0].get("task_names") or []
    metadata = {
        "job_name": job_name,
        "config": str(config_path),
        "config_snapshot": config,
        "expected_trajectories": len(tasks) * int(config["n_attempts"]),
        "task_count": len(tasks),
        "attempts_per_task": int(config["n_attempts"]),
        "started_at": datetime.now(UTC).isoformat(),
        "power_agent_git_commit": git_hash(ROOT),
        "benchmark_git_commit": git_hash(args.benchmark_root),
        "harbor_version": subprocess.check_output(
            [str(args.harbor), "--version"], text=True
        ).strip(),
        "model_id": model,
        "api_base": api_base,
        "dry_run": args.dry_run,
    }
    run_dir = ROOT / "artifacts" / "runs" / job_name
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved_config = run_dir / "resolved_config.yaml"
    resolved_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    metadata["resolved_config"] = str(resolved_config)
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    command = [str(args.harbor), "run", "--config", str(resolved_config), "--job-name", job_name]
    print(json.dumps({"command": command, **metadata}, indent=2))
    if args.dry_run:
        return
    environment = os.environ.copy()
    environment["PYTHONPATH"] = ":".join(
        [
            str(args.benchmark_root / "terminus_self_evolve/upstream/harbor-0.18.0/package"),
            str(args.benchmark_root),
            str(ROOT),
            environment.get("PYTHONPATH", ""),
        ]
    ).rstrip(":")
    environment["NO_PROXY"] = "109.22.115.83,127.0.0.1,localhost"
    for name in (
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "all_proxy",
    ):
        environment.pop(name, None)
    returncode = 1
    try:
        completed = subprocess.run(command, cwd=args.benchmark_root, env=environment, check=False)
        returncode = completed.returncode
        metadata["status"] = "completed" if returncode == 0 else "failed"
    except KeyboardInterrupt:
        returncode = 130
        metadata["status"] = "interrupted"
    finally:
        metadata["finished_at"] = datetime.now(UTC).isoformat()
        metadata["returncode"] = returncode
        (run_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
    raise SystemExit(returncode)


if __name__ == "__main__":
    main()
