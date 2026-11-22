#!/usr/bin/env python3
"""Merge completed one-attempt trials into the canonical result directory."""
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path


def main(src: str, dst: str) -> None:
    source, target = Path(src), Path(dst)
    target.mkdir(parents=True, exist_ok=True)
    target_id = json.loads((target / "result.json").read_text())["id"]
    copied = 0
    for trial in source.iterdir():
        result = trial / "result.json"
        reward = trial / "verifier" / "reward.txt"
        if not trial.is_dir() or not result.exists():
            continue
        destination = target / trial.name
        if destination.exists():
            continue
        shutil.copytree(trial, destination)
        data = json.loads((destination / "result.json").read_text())
        data["trial_uri"] = destination.as_uri()
        cfg = data.get("config", {})
        cfg["trials_dir"] = target.name
        data["config"] = cfg
        (destination / "result.json").write_text(json.dumps(data, indent=2) + "\n")
        config_file = destination / "config.json"
        if config_file.exists():
            cfg = json.loads(config_file.read_text())
            cfg["trials_dir"] = target.name
            cfg["job_id"] = target_id
            config_file.write_text(json.dumps(cfg, indent=2) + "\n")
        copied += 1

    trials = []
    for trial in target.iterdir():
        result = trial / "result.json"
        reward = trial / "verifier" / "reward.txt"
        if trial.is_dir() and result.exists():
            try:
                data = json.loads(result.read_text())
                value = float(reward.read_text().strip()) if reward.exists() else None
                trials.append((trial.name, data, value))
            except (ValueError, json.JSONDecodeError):
                pass
    rewards = {"0.0": [], "1.0": []}
    errors = {}
    for name, data, value in trials:
        if value is not None:
            rewards.setdefault(str(value), []).append(name)
        info = data.get("exception_info") or {}
        if value is None:
            error_type = info.get("exception_type") or "MissingReward"
            errors.setdefault(error_type, []).append(name)
    completed = [(name, data, value) for name, data, value in trials if value is not None]
    mean = sum(value for _, _, value in completed) / len(completed) if completed else 0.0
    root_file = target / "result.json"
    root = json.loads(root_file.read_text())
    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    root["n_total_trials"] = 69
    root["updated_at"] = now
    root["finished_at"] = now if len(trials) >= 69 else None
    errored = sum(len(v) for v in errors.values())
    root["stats"] = {
        "n_completed_trials": len(completed),
        "n_errored_trials": errored,
        "n_running_trials": 0,
        "n_pending_trials": max(0, 69 - len(completed) - errored),
        "n_cancelled_trials": 0,
        "n_retries": 0,
        "evals": {"online-power-smc__Qwen/Qwen3.6-35B-A3B__tasks": {
            "n_trials": len(completed),
            "n_errors": errored,
            "metrics": [{"mean": mean}],
            "pass_at_k": {},
            "reward_stats": {"reward": rewards},
            "exception_stats": errors,
        }},
        "n_input_tokens": None,
        "n_cache_tokens": None,
        "n_output_tokens": None,
        "cost_usd": None,
    }
    root_file.write_text(json.dumps(root, indent=2) + "\n")
    print(json.dumps({"copied": copied, "total_results": len(trials), "completed": len(completed), "errors": errored}))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} SOURCE TARGET")
    main(sys.argv[1], sys.argv[2])
