"""Reuse v78 outcomes; after each original queue drains, rerun wall-time stops."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.analyze_v68_results import events_for, result_metadata
from scripts.run_tb21_v78_full89 import FULL_MANIFEST, PILOT_MANIFEST, ROOT, RUNNER, process_alive, save


def duration(row):
    timing = row.get('agent_execution') or {}
    try:
        return (datetime.fromisoformat(timing['finished_at']) -
                datetime.fromisoformat(timing['started_at'])).total_seconds()
    except (KeyError, TypeError, ValueError):
        return 0


def time_limited(row):
    kind = (row.get('exception') or {}).get('exception_type', '')
    if kind == 'AgentTimeoutError':
        return True
    event = row.get('interruption') or {}
    reason = event.get('reason') or row.get('stop_reason')
    # A single request timeout is not the total task time budget.
    return reason == 'SamplingBudgetExhausted' or (
        reason == 'TimeoutError' and duration(row) >= 3300)


def audit(manifest, cell):
    pilot = json.loads(PILOT_MANIFEST.read_text())
    sources = (manifest.get('feedback_validation', []) if cell['arm'] == 'feedback'
               else pilot['cells'])
    sources = [c for c in sources if c['arm'] == cell['arm'] and c['seed'] == cell['seed']]
    sources.append(cell)
    latest = {}
    for source in sources:
        for path in Path(source['job']).glob('*/result.json'):
            row = result_metadata(path)
            if not row['finished_at']:
                continue
            old = latest.get(row['task'])
            if old is None or row['finished_at'] > old['finished_at']:
                latest[row['task']] = row
    return [row for row in (events_for(r) for r in latest.values()) if time_limited(row)]


def refresh(manifest):
    policy = manifest.setdefault('timeout_extension', {})
    policy.update(agent_timeout_sec=7200, sampling_budget_sec=7200,
        sampling_boundary_reserve_sec=180,
        strategy='reuse non-wall-time-limited outcomes; drain existing queues, then rerun only wall-time stops',
        verifier_policy='original task verifier limits unchanged',
        token_and_turn_limits='unchanged', updated_at=datetime.now(timezone.utc).isoformat())
    for cell in manifest['cells']:
        key = f"{cell['arm']}-{cell['seed']}"
        state = policy.setdefault('queues', {}).setdefault(key, {})
        if state.get('status') in ('launched', 'no_timeouts'):
            continue
        rows = audit(manifest, cell)
        tasks = sorted(row['task'] for row in rows)
        name = f"tb21-v78-2h-{cell['arm']}-seed{cell['seed']}-remote{cell['host']}-20261006"
        config_path = ROOT/'artifacts'/f'{name}.json'
        if tasks:
            raw = json.loads(Path(cell['config']).read_text())
            raw['job_name'] = name
            raw['datasets'][0]['task_names'] = tasks
            agent = raw['agents'][0]
            agent['concurrency_group'] = name
            agent['override_timeout_sec'] = 7200
            agent['kwargs']['sampling_budget_sec'] = 7200
            # Explicitly disable any optional lower agent cap.
            agent['max_timeout_sec'] = None
            config_path.write_text(json.dumps(raw, indent=2)+'\n')
        state.update(tasks=tasks, superseded_results=[r['result'] for r in rows],
                     config=str(config_path) if tasks else None,
                     status='waiting_original_queue' if process_alive(cell['pid']) else 'ready')
        if process_alive(cell['pid']):
            continue
        if not tasks:
            state['status'] = 'no_timeouts'
            save(manifest)
            continue
        job = ROOT/'jobs'/name
        if job.exists():
            raise RuntimeError(f'Refusing duplicate launch for existing job: {job}')
        retry = dict(arm=cell['arm'], host=cell['host'], seed=cell['seed'],
            job=str(job), config=str(config_path), log=str(ROOT/'logs'/f'{name}.log'),
            source_snapshot=cell['source_snapshot'], pid=None, expected_tasks=len(tasks),
            pending_tasks=tasks, concurrency=2, status='prepared')
        manifest.setdefault('timeout_extension_cells', []).append(retry)
        save(manifest)
        with Path(retry['log']).open('ab') as stream:
            proc = subprocess.Popen(['bash', str(RUNNER), '--config-plan', str(config_path), '--run'],
                cwd=ROOT, env=dict(os.environ, V78_SOURCE_SNAPSHOT=cell['source_snapshot']),
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True)
        retry.update(pid=proc.pid, status='launched', launched_at=datetime.now(timezone.utc).isoformat())
        state.update(status='launched', pid=proc.pid)
        save(manifest)
        print(json.dumps(dict(launched=key, tasks=tasks, pid=proc.pid)), flush=True)
    policy['identified_timeout_attempts'] = sum(len(s['tasks']) for s in policy['queues'].values())
    policy['status'] = ('all_retry_queues_scheduled' if all(
        s['status'] in ('launched', 'no_timeouts') for s in policy['queues'].values())
        else 'monitoring_original_queues')
    save(manifest)
    return policy


def monitor():
    while True:
        policy = refresh(json.loads(FULL_MANIFEST.read_text()))
        if policy['status'] == 'all_retry_queues_scheduled':
            return
        time.sleep(120)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--monitor', action='store_true')
    parser.add_argument('--start', action='store_true')
    args = parser.parse_args()
    if args.monitor:
        monitor()
    else:
        manifest = json.loads(FULL_MANIFEST.read_text())
        policy = refresh(manifest)
        if args.start:
            pid = policy.get('monitor_pid')
            proc_path = Path(f'/proc/{pid}/cmdline') if pid else None
            alive = bool(proc_path and proc_path.exists() and
                         b'scripts.extend_v78_timeouts' in proc_path.read_bytes())
            if not alive:
                log = ROOT/'logs/v78_timeout_extension_monitor_20261006.log'
                with log.open('ab') as stream:
                    proc = subprocess.Popen([sys.executable, '-m', 'scripts.extend_v78_timeouts', '--monitor'],
                        cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                        start_new_session=True)
                policy.update(monitor_pid=proc.pid, monitor_log=str(log))
                save(manifest)
        print(json.dumps(policy, indent=2))
