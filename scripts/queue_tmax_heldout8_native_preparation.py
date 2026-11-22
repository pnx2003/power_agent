"""Prepare the frozen eight heldout source environments, with no actor/labels.

Only public environment source and preparation manifests are consumed. Each
original public post is launched once; failures never cause implicit retries.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/cpfs01/pnx/power_agent')
OUTPUT = ROOT / 'artifacts/tmax_heldout8_native_preparation_queue_20261011.json'
COSTS = ROOT / 'artifacts/tmax_heldout8_native_preparation_costs_20261011.json'
AUDIT = ROOT / 'artifacts/tmax_heldout8_native_source_preparation_audit_20261011.json'
CACHE = ROOT / 'artifacts/tmax_native_heldout_image_cache_20261011'
PROTOCOL = ROOT / 'artifacts/paired_training_cohort16_initial_head_barrier_protocol_20261011.json'
PREFIX = ROOT / 'artifacts/tmax_original_common_base_prefix_cache_20261011/public20261011.json'
WHEELS = ROOT / 'artifacts/tmax_public_base_wheel_cache_20261011/task_000000_c19dda5b/manifest.json'
PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
PROXIES = ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY')


def utc():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def main():
    if OUTPUT.exists():
        raise RuntimeError('Heldout preparation queue already claimed; do not duplicate')
    protocol = json.loads(PROTOCOL.read_text())
    planned = [r for r in protocol['rows'] if r['split'] == 'heldout']
    audited = json.loads(AUDIT.read_text())['rows']
    assert [r['task'] for r in planned] == [r['task'] for r in audited]
    assert len(planned) == 8
    state = dict(pid=os.getpid(), phase='running_original_heldout_preparations', started_at=utc(),
                 protocol=str(PROTOCOL), source_audit=str(AUDIT), model_calls=0,
                 heldout_actor_or_verifier_calls=0, hidden_verifier_read_or_uploaded=False,
                 fixed_original_task_order=[r['task'] for r in planned],
                 maximum_parallel_owned_native_preparations=3, children=[],
                 no_automatic_retry=True, original_training_caches_or_queues_modified=False)
    processes = {}
    next_task = 0

    def save():
        state['at'] = utc()
        OUTPUT.write_text(json.dumps(state, indent=2) + '\n')
        rows = []
        for child in state['children']:
            row = read_json(child['preparation_manifest']) or {}
            actual = row.get('tasks', {}).get(child['task'], {})
            cache = read_json(CACHE / (child['task'] + '.json')) or {}
            rows.append(dict(task=child['task'], split='heldout', preparation_pid=child.get('pid'),
                             original_resources=child['declared_resources'],
                             preparation_started_at=actual.get('started_at', child['claimed_at']),
                             preparation_ended_at=actual.get('ended_at'),
                             actual_elapsed_seconds=actual.get('elapsed_sec'),
                             owned_vm_session=actual.get('vm_session'),
                             preparation_passed=actual.get('passed'),
                             cleanup_complete=actual.get('cleanup_complete', False),
                             exported_archive_bytes=cache.get('archive_bytes'),
                             actor_returned_tokens=0, verifier_calls=0,
                             dollar_cost=None, dollar_cost_reason='Cloud billing not inferred from walltime'))
        COSTS.write_text(json.dumps(dict(at=state['at'], scope='Heldout environment preparation only, separate from training and actors',
            completed_owned_preparation_seconds=sum(r['actual_elapsed_seconds'] or 0 for r in rows),
            actor_calls=0, model_calls=0, verifier_calls=0, rows=rows), indent=2) + '\n')

    save()
    while True:
        active = 0
        for child in state['children']:
            meta = read_json(child['preparation_manifest'])
            row = (meta or {}).get('tasks', {}).get(child['task'], {})
            process = processes[child['task']]
            if row.get('cleanup_complete'):
                child.update(phase='native_preparation_completed_and_cleaned',
                             passed=row.get('passed'), ended_at=row.get('ended_at'))
            elif process.poll() is not None:
                child.update(phase='preparation_process_terminal_without_cleanup_gate',
                             observed_process_exit_code=process.returncode,
                             passed=False, cleanup_complete=False,
                             error=row.get('error', 'Owned preparation process ended before its terminal cleanup evidence'))
                # A crashed process with an unknown VM remains an occupied
                # slot and is surfaced to the owner; never orphan a fourth VM.
                active += 1
            else:
                active += 1
        state['active_owned_native_preparations'] = active
        if next_task < len(planned) and active < 3:
            original = planned[next_task]
            audit = audited[next_task]
            task = original['task']
            label = 'heldout8_' + task.rsplit('_', 1)[1]
            manifest = ROOT / 'artifacts' / ('tmax_training_environment_probe_' + label + '_20261011.json')
            if manifest.exists():
                raise RuntimeError('Heldout preparation already exists; no implicit replay: ' + task)
            command = [PYTHON, '-m', 'scripts.probe_tmax_training_environment', '--task', task,
                       '--run-label', label, '--task-root', str(ROOT / 'data/tmax_executable_cohort16_tasks_20261011'),
                       '--native-cache-directory', str(CACHE)]
            if audit['original_prefix_bytes_equal']:
                command += ['--native-build-cache-record', str(PREFIX), '--native-original-prefix-stage',
                            '--retry-original-public-base', '--public-setup-wheel-manifest', str(WHEELS)]
            else:
                command += ['--preserve-prepared-image']
            child = dict(task=task, split='heldout', label=label, phase='claimed_once',
                         declared_resources=audit['original_environment'],
                         original_actor_seconds=audit['original_actor_seconds'],
                         original_verifier_seconds=audit['original_verifier_seconds'],
                         claimed_at=utc(), preparation_manifest=str(manifest), command=command,
                         log=str(ROOT / 'logs' / ('tmax_training_environment_probe_' + label + '_20261011.log')))
            state['children'].append(child)
            save()
            environment = os.environ.copy()
            for key in PROXIES:
                environment.pop(key, None)
            environment['PYTHONPATH'] = str(ROOT) + ':/cpfs01/pnx/terminal-bench-2-1'
            environment['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
            with Path(child['log']).open('a') as handle:
                process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                           stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            processes[task] = process
            child.update(pid=process.pid, phase='launched', launched_at=utc())
            next_task += 1
            save()
            time.sleep(3)
            continue
        if next_task == len(planned) and active == 0:
            state.update(phase='finished', ended_at=utc(),
                         all_original_heldout_native_preparations_passed=all(c.get('passed') for c in state['children']))
            save()
            return
        save()
        time.sleep(20)


if __name__ == '__main__':
    main()
