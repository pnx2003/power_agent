"""Finish a known running trial, then cancel its old queue to avoid duplicates."""

import argparse
import json
import os
from pathlib import Path
import signal
import time


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--command-match', required=True)
    args = parser.parse_args()
    command_file = Path(f'/proc/{args.pid}/cmdline')
    while command_file.exists():
        if args.command_match not in command_file.read_text():
            break
        if args.result.exists():
            try:
                result = json.loads(args.result.read_text())
            except (json.JSONDecodeError, OSError):
                result = {}
            if result.get('finished_at'):
                os.kill(args.pid, signal.SIGINT)
                print(f'Finished {args.result.parent.name}; stopped original queue {args.pid}', flush=True)
                break
        time.sleep(.5)
