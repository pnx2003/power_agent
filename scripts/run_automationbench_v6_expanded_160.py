#!/usr/bin/env python3
"""Run the new v6 tasks on 160, then merge them into the existing 32-task run."""
import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path('/cpfs01/pnx/automationbench-runs/power-mh-qwen36-1024-unbounded-v6-remote145-affected-20260926')
EXPANSION = OUTPUT / 'remote160-expansion'


def task_names():
    expanded = [task['name'] for task in json.loads(
        (OUTPUT / 'expanded-rerun-plan.json').read_text())['tasks']]
    first = {task['name'] for task in json.loads(
        (OUTPUT / 'rerun-plan.json').read_text())['tasks']}
    names = [name for name in expanded if name not in first]
    if len(first) != 32 or len(expanded) != 154 or len(names) != 122:
        raise RuntimeError('AutomationBench v6 task partition changed')
    return names


def wait_for_runner(pid):
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        select.select([fd], [], [])
    finally:
        os.close(fd)


def merge_results():
    sys.path.insert(0, str(ROOT))
    from scripts.run_automationbench_power import read_json, save_aggregate, write_json

    original = read_json(OUTPUT / 'power-scored.json')
    extra = read_json(EXPANSION / 'power-scored.json')
    by_name = {item['name']: item for item in original['tasks']}
    for item in extra['tasks']:
        if item['name'] in by_name:
            raise RuntimeError(f'Overlapping AutomationBench result: {item["name"]}')
        by_name[item['name']] = item
    if len(by_name) != 154:
        raise RuntimeError(f'Expected 154 completed tasks, found {len(by_name)}')

    for folder in ('tasks', 'traces', 'events'):
        for source in (EXPANSION / folder).glob('*'):
            target = OUTPUT / folder / source.name
            if not target.exists():
                os.link(source, target)

    metadata = dict(original['meta'])
    metadata['total_tasks'] = len(by_name)
    metadata['api_bases'] = [original['meta']['api_base'], extra['meta']['api_base']]
    metadata['partitions'] = {'remote145': 32, 'remote160': 122}
    metadata['max_concurrent_total'] = 16
    save_aggregate(OUTPUT / 'power-scored.json',
                   results=list(by_name.values()), metadata=metadata)
    manifest = read_json(OUTPUT / 'manifest.json')
    manifest['total_tasks'] = len(by_name)
    manifest['api_bases'] = metadata['api_bases']
    manifest['partitions'] = metadata['partitions']
    manifest['max_concurrent_total'] = 16
    write_json(OUTPUT / 'manifest.json', manifest)
    print(f'Merged {len(by_name)} AutomationBench tasks into {OUTPUT}', flush=True)


def finalize_manifest_after(pid):
    wait_for_runner(pid)
    sys.path.insert(0, str(ROOT))
    from scripts.run_automationbench_power import read_json, write_json

    scored = read_json(OUTPUT / 'power-scored.json')
    if len(scored['tasks']) != 154:
        raise RuntimeError('Expanded AutomationBench results were not merged')
    manifest = read_json(OUTPUT / 'manifest.json')
    manifest['total_tasks'] = 154
    manifest['api_bases'] = scored['meta']['api_bases']
    manifest['partitions'] = scored['meta']['partitions']
    manifest['max_concurrent_total'] = 16
    write_json(OUTPUT / 'manifest.json', manifest)
    print('Finalized 154-task AutomationBench manifest', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait-for-pid', type=int, default=767771)
    parser.add_argument('--finalize-manifest-after-pid', type=int)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if args.finalize_manifest_after_pid is not None:
        finalize_manifest_after(args.finalize_manifest_after_pid)
        return
    names = task_names()
    print(json.dumps({'new_tasks': len(names), 'output': str(OUTPUT),
                      'partition': str(EXPANSION), 'endpoint': '109.22.128.160:18600',
                      'concurrency': 8, 'wait_for_pid_before_merge': args.wait_for_pid}),
          flush=True)
    if args.plan_only:
        return
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY',
                'all_proxy', 'ALL_PROXY'):
        os.environ.pop(key, None)
    os.environ.setdefault('OPENAI_API_KEY', 'EMPTY')
    command = [sys.executable, '-u', str(ROOT / 'scripts/run_automationbench_power.py'),
               '--api-base', 'http://109.22.128.160:18600/v1',
               '--output-dir', str(EXPANSION), '--max-concurrent', '8',
               '--block-size', '1024', '--block-count', '0', '--mcmc-steps', '4',
               '--alpha', '2', '--proposal-temperature', '0.5',
               '--max-steps', '50', '--max-output-tokens', '80000',
               '--task-timeout-seconds', '14400', '--task-names', ','.join(names)]
    subprocess.run(command, check=True)
    wait_for_runner(args.wait_for_pid)
    merge_results()


if __name__ == '__main__':
    main()
