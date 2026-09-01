"""Deterministic, reward-independent Terminal-Bench task splits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

SPLIT_SALT = "power-agent-v1:"


def deterministic_split(task_names: list[str], dev_size: int = 20) -> dict[str, object]:
    unique = sorted(set(task_names))
    if len(unique) != len(task_names):
        raise ValueError("task names must be unique")
    if not 0 < dev_size < len(unique):
        raise ValueError("dev_size must be between 1 and len(tasks)-1")
    ranked = sorted(
        (
            hashlib.sha256((SPLIT_SALT + task).encode()).hexdigest(),
            task,
        )
        for task in unique
    )
    dev = [task for _, task in ranked[:dev_size]]
    test = [task for _, task in ranked[dev_size:]]
    return {
        "schema_version": 1,
        "method": 'sort by SHA256("power-agent-v1:" + task_name)',
        "salt": SPLIT_SALT,
        "num_tasks": len(unique),
        "dev_size": len(dev),
        "test_size": len(test),
        "dev": dev,
        "test": test,
        "hashes": {task: digest for digest, task in ranked},
    }


def discover_tasks(tasks_dir: str | Path) -> list[str]:
    root = Path(tasks_dir)
    return sorted(path.name for path in root.iterdir() if path.is_dir())


def write_split(split: dict[str, object], output: str | Path) -> None:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2, sort_keys=True) + "\n", encoding="utf-8")
