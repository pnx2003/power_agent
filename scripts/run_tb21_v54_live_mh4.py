"""Resume only affected/unfinished v53 tasks, with a separate QEMU validation."""

import argparse
import asyncio
import json
from pathlib import Path

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig
from scripts.run_tb21_v52_mh2_selected_full_shard import all_tasks, SHARDS
from scripts.run_tb21_v53_mh4_selected_full_shard import build_config as previous_config

ROOT = Path('/cpfs01/pnx/power_agent')
MANIFEST = ROOT / 'logs/tb21_v54_resume_manifest.json'
QEMU = ['qemu-startup', 'qemu-alpine-ssh']


def prepare():
    observed = {}
    for tag, _, _ in SHARDS:
        job = ROOT / f'jobs/exact-token-trajectory-v53-mh4-selected-full-{tag}-20260922'
        for trial in sorted(job.glob('*__*')):
            task = trial.name.split('__')[0]
            reasons = []
            reward = trial / 'verifier/reward.txt'
            if not reward.exists() or not (trial / 'result.json').exists():
                reasons.append('unfinished')
            events = trial / 'agent/cumulative_mcmc_events.jsonl'
            if events.exists():
                for line in events.read_text().splitlines():
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get('event') == 'exact_token_mcmc_deferred' and event.get('reason') == 'incumbent_requires_live_process_state':
                        reasons.append('live_process_skipped_mh')
                    if event.get('event') == 'sample' and event.get('terminal'):
                        if event.get('sample_id') and 'live_process_skipped_mh' in reasons:
                            reasons.append('live_terminal_archive_unavailable')
            observed[task] = dict(source=str(trial), reasons=sorted(set(reasons)),
                                  reward=float(reward.read_text()) if reward.exists() else None)
    rows = []
    for task in all_tasks():
        row = dict(task=task, **observed.get(task, dict(source=None, reasons=['not_started'], reward=None)))
        if task in QEMU and not row['reasons']:
            row['reasons'] = ['qemu_terminal_session_regression']
        row['rerun'] = bool(row['reasons'])
        rows.append(row)
    MANIFEST.write_text(json.dumps(dict(tasks=rows), indent=2) + '\n')
    print(json.dumps(dict(total=len(rows), preserved=sum(not r['rerun'] for r in rows),
                         rerun=sum(r['rerun'] for r in rows), manifest=str(MANIFEST))), flush=True)


def build_config(shard, pilot=False):
    raw = previous_config(shard).model_dump(mode='json')
    if pilot:
        tasks = QEMU
        tag = 'qemu-pilot'
    else:
        rows = json.loads(MANIFEST.read_text())['tasks']
        tasks = [r['task'] for r in rows if r['rerun'] and r['task'] not in QEMU][shard::2]
        tag = SHARDS[shard][0]
    raw.update(job_name=f'exact-token-trajectory-v54-live-mh4-{tag}-20260922',
               n_concurrent_trials=2 if pilot else 16)
    raw['datasets'][0]['task_names'] = tasks
    agent = raw['agents'][0]
    agent.update(name='v54-live-preserved-mh4', n_concurrent=2 if pilot else 16,
                 concurrency_group=f'v54-{tag}')
    agent['kwargs'].update(mcmc_steps=4, defer_mcmc_while_busy=False,
                           sampling_seed=20260953)
    # Same seed and budgets as v53; only implementation changes.
    return JobConfig.model_validate(raw)


async def run(args):
    config = build_config(args.shard, args.pilot)
    EnvironmentFactory.run_preflight(type=config.environment.type,
                                    import_path=config.environment.import_path)
    job = await Job.create(config)
    print(json.dumps(dict(job=config.job_name, tasks=config.datasets[0].task_names,
                          implementation_version='2026.09.22.1', mcmc_steps=4,
                          live_incumbent='paused_in_original_container',
                          cut_space='restorable_policy_tokens_only')), flush=True)
    await job.run()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--shard', type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        asyncio.run(run(args))
