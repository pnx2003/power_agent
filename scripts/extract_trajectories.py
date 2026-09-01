#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from power_agent.extract import extract_job, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("job_dir")
    parser.add_argument("--output", default="artifacts/trajectories.jsonl")
    parser.add_argument("--harbor-version")
    args = parser.parse_args()
    version = args.harbor_version
    if version is None:
        try:
            version = subprocess.check_output(["harbor", "--version"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            version = None
    records = extract_job(args.job_dir, harbor_version=version)
    write_jsonl(records, args.output)
    valid = sum(record.status == "complete" for record in records)
    print(f"extracted {len(records)} trajectories ({valid} valid) to {args.output}")


if __name__ == "__main__":
    main()
