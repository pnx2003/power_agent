"""Preserve a zero-call image failure and register a fresh full80k attempt."""
import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_grounded_repair_round73 import write


def refill(task, arm, attempt, environment_import_path=None,
           experiment_tag='round84_20261013', worker_script='tb21_full80k_round84.py'):
    artifacts = ROOT / 'artifacts'
    queue_path = artifacts / f'tb21_full80k_queue_{experiment_tag}.json'
    manifest_path = artifacts / f'tb21_full80k_manifest_{experiment_tag}.json'
    queue = json.loads(queue_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    source = Path(manifest['source_snapshot'])
    source_files = ['power_agent/full_action_semantic_sampling_round84.py',
                    'power_agent/semantic_repair_sampling_round77.py',
                    'power_agent/tb21_completion_aware_round68.py']
    source_before = {name: (source / name).read_bytes() for name in source_files}
    old = next(r for r in queue['rows'] if r['task'] == task and r['arm'] == arm)
    outcome = json.loads(Path(old['outcome']).read_text())
    assert old['phase'] == 'driver_terminal' and not process_live(old['pid'])
    assert outcome['raw_reward'] is None and outcome['physical_RPC']['requests'] == 0
    assert outcome['cleanup_complete']
    error = outcome['original_exception']
    assert 'Explicit original-image transports failed' in (error['exception_message'] + '\n' + error['exception_traceback'])
    original_name = old['name'].split('_environment_refill')[0]
    new_name = original_name + f'_environment_refill{attempt}'
    config_path = Path(old['configuration']).with_name(new_name + '.json')
    tag = f'{task}_{arm}_environment_refill{attempt}'
    queue_backup = artifacts / f'tb21_full80k_queue_{experiment_tag}.before_{tag}.json'
    manifest_backup = artifacts / f'tb21_full80k_manifest_{experiment_tag}.before_{tag}.json'
    log_path = ROOT / 'logs' / f'full80k_{tag}_coordinator_{experiment_tag}.log'
    assert not any(p.exists() for p in (config_path, queue_backup, manifest_backup, log_path))

    config = json.loads(Path(old['configuration']).read_text())
    original_config = copy.deepcopy(config)
    config['trial_name'] = new_name
    config['agent']['concurrency_group'] = new_name
    if environment_import_path:
        config['environment']['import_path'] = environment_import_path
    comparison = copy.deepcopy(config)
    comparison['trial_name'] = original_config['trial_name']
    comparison['agent']['concurrency_group'] = original_config['agent']['concurrency_group']
    comparison['environment']['import_path'] = original_config['environment']['import_path']
    assert comparison == original_config

    coordinator_pid = queue['pid']
    command = Path(f'/proc/{coordinator_pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    assert (f'scripts/{worker_script} --resume' in command
            or f'-m scripts.{Path(worker_script).stem} --resume' in command)
    os.kill(coordinator_pid, signal.SIGTERM)
    for _ in range(50):
        if not process_live(coordinator_pid):
            break
        time.sleep(.1)
    assert not process_live(coordinator_pid)

    queue = json.loads(queue_path.read_text())
    workers = [r['pid'] for r in queue['rows'] if r['phase'] == 'driver_started']
    before = {str(pid): process_live(pid) for pid in workers}
    queue_backup.write_bytes(queue_path.read_bytes())
    manifest_backup.write_bytes(manifest_path.read_bytes())
    old = next(r for r in queue['rows'] if r['task'] == task and r['arm'] == arm)
    new = copy.deepcopy(next(r for r in manifest['rows'] if r['name'] == old['name']))
    write(config_path, config)
    new.update(name=new_name, configuration=str(config_path),
               outcome=str(Path(old['outcome']).parent.parent / new_name / 'outcome.json'),
               phase='registered', replaces_unscored_attempt=old['name'])
    record = dict(task=task, arm=arm, row=old,
                  reason='Proved zero-call original-image transport failure; no official grade; cleanup complete.',
                  replacement=new_name)
    manifest.setdefault('infrastructure_attempts', []).append(record)
    manifest['rows'] = [new if r['name'] == old['name'] else r for r in manifest['rows']]
    queue['rows'] = [copy.deepcopy(new) if r['name'] == old['name'] else r for r in queue['rows']]
    write(manifest_path, manifest)
    write(queue_path, queue)

    with log_path.open('x') as stream:
        process = subprocess.Popen([sys.executable, 'scripts/' + worker_script, '--resume'],
                                   cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(2)
    evidence = dict(checked_at=datetime.now(timezone.utc).isoformat(),
                    failed_attempt=old['outcome'], failed_attempt_retained=Path(old['outcome']).exists(),
                    raw_reward=outcome['raw_reward'], requests=outcome['physical_RPC']['requests'],
                    cleanup_complete=outcome['cleanup_complete'],
                    configuration_equal_except_names_and_declared_environment_import=comparison == original_config,
                    environment_recovery_import_path=environment_import_path,
                    comparison_restores_environment_import_path=True,
                    replacement=new, queue_backup=str(queue_backup), manifest_backup=str(manifest_backup),
                    old_coordinator_pid=coordinator_pid, new_coordinator_pid=process.pid,
                    new_coordinator_live=process_live(process.pid), worker_live_before=before,
                    worker_live_after={str(pid): process_live(pid) for pid in workers},
                    frozen_source_files_unchanged={name: (source / name).read_bytes() == data
                                                  for name, data in source_before.items()},
                    graded_trials_retried=0,
                    preserved_infrastructure_attempt_count=len(manifest['infrastructure_attempts']))
    evidence_path = artifacts / f'full80k_{tag}_evidence_{experiment_tag}.json'
    write(evidence_path, evidence)
    print(json.dumps(evidence))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=True)
    parser.add_argument('--arm', required=True, choices=['base80k', 'full_semantic80k'])
    parser.add_argument('--attempt', required=True, type=int)
    parser.add_argument('--environment-import-path')
    parser.add_argument('--experiment-tag', default='round84_20261013')
    parser.add_argument('--worker-script', default='tb21_full80k_round84.py')
    args = parser.parse_args()
    refill(args.task, args.arm, args.attempt, args.environment_import_path,
           args.experiment_tag, args.worker_script)
