#!/usr/bin/env python3
"""Rerun all v5 partial-score losses and engineering-affected tasks on 145."""
import argparse
import json
import os
from pathlib import Path
import select
import sys

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'artifacts/automationbench_v5_partial_decreases_20260926.json'
OUTPUT = Path('/cpfs01/pnx/automationbench-runs/power-mh-qwen36-1024-unbounded-v6-remote145-affected-20260926')


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--wait-for-pid', type=int)
    options, remaining = parser.parse_known_args()
    audit = json.loads(AUDIT.read_text())
    affected = [task for task in audit['all_task_diagnostics']
                if not task['terminal'] or task['malformed_tool_turns']
                or task['score'] < task['baseline'] - 1e-9]
    if not affected:
        raise SystemExit('No affected tasks in audit')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'expanded-rerun-plan.json').write_text(json.dumps({
        'source_audit': str(AUDIT), 'count': len(affected),
        'partial_score_decreases': sum(task['score'] < task['baseline'] - 1e-9 for task in affected),
        'token_cap_affected': sum(not task['terminal'] for task in affected),
        'malformed_tool_affected': sum(bool(task['malformed_tool_turns']) for task in affected),
        'wait_for_pid': options.wait_for_pid,
        'tasks': affected,
    }, indent=2) + '\n')
    if options.wait_for_pid is not None:
        try:
            fd = os.pidfd_open(options.wait_for_pid)
        except ProcessLookupError:
            print(f'Previous runner {options.wait_for_pid} already exited.', flush=True)
        else:
            print(f'Queued {len(affected)}-task resume after PID {options.wait_for_pid}; '
                  'completed successful runs will be reused.', flush=True)
            try:
                select.select([fd], [], [])
            finally:
                os.close(fd)
    print(f'Starting {len(affected)}-task resume on 145 with concurrency 8.', flush=True)
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        os.environ.pop(key, None)
    os.environ.setdefault('OPENAI_API_KEY', 'EMPTY')
    args = [sys.executable, '-u', str(ROOT / 'scripts/run_automationbench_power.py'),
            '--api-base', 'http://109.22.128.145:18600/v1',
            '--output-dir', str(OUTPUT), '--max-concurrent', '8',
            '--block-size', '1024', '--block-count', '0', '--mcmc-steps', '4',
            '--alpha', '2', '--proposal-temperature', '0.5',
            '--max-steps', '50', '--max-output-tokens', '80000',
            '--task-timeout-seconds', '14400',
            '--task-names', ','.join(task['name'] for task in affected),
            *remaining]
    os.execv(sys.executable, args)


if __name__ == '__main__':
    main()
