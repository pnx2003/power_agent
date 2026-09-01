#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from power_agent.splits import deterministic_split, discover_tasks, write_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks-dir", default="/cpfs01/pnx/terminal-bench-2-1/tasks")
    parser.add_argument("--output", default="artifacts/task_split.json")
    parser.add_argument("--dev-size", type=int, default=20)
    args = parser.parse_args()
    split = deterministic_split(discover_tasks(args.tasks_dir), args.dev_size)
    write_split(split, args.output)
    print(f"wrote {len(split['dev'])} dev and {len(split['test'])} test tasks to {args.output}")


if __name__ == "__main__":
    main()
