"""Register ungraded image failures after the original-image canary passes."""
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time

from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_grounded_repair_round73 import write

ROOT = Path('/cpfs01/pnx/power_agent')
ENVIRONMENT = 'scripts.tb21_classic_store_recovery_round89:ClassicStoreEnvironment'


def main():
    artifacts = ROOT / 'artifacts'
    proof = json.loads((artifacts / 'tb21_classic_store_canary_round89_20261013/proof.json').read_text())
    assert proof.get('passed') and proof.get('cleanup_complete')
    assert proof['model_calls'] == 0 and proof['original_resources_verified']
    queue_path = artifacts / 'tb21_full80k_queue_round84_20261013.json'
    manifest_path = artifacts / 'tb21_full80k_manifest_round84_20261013.json'
    queue = json.loads(queue_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    source = Path(manifest['source_snapshot'])
    agent_paths = ['power_agent/full_action_semantic_sampling_round84.py',
                   'power_agent/semantic_repair_sampling_round77.py',
                   'power_agent/tb21_completion_aware_round68.py']
    before_source = {name: (source / name).read_bytes() for name in agent_paths}
    session_diagnostic = json.loads((artifacts / 'full80k_registry_manifest_and_pov_session_round84_20261013.json').read_text())
    replacements = []
    for row in queue['rows']:
        if row['phase'] != 'driver_terminal':
            continue
        outcome = json.loads(Path(row['outcome']).read_text())
        error = outcome.get('original_exception') or {}
        text = (error.get('exception_message') or '') + '\n' + (error.get('exception_traceback') or '')
        if outcome.get('raw_reward') is not None:
            continue
        image_failure = 'Explicit original-image transports failed' in text
        session_failure = row['task'] == 'build-pov-ray' and row['arm'] == 'full_semantic80k' and error.get('exception_type') == 'AgentBayTransportError'
        if not (image_failure or session_failure):
            continue
        assert not process_live(row['pid'])
        if image_failure:
            assert outcome['physical_RPC']['requests'] == 0 and outcome['cleanup_complete']
        else:
            log = (Path(row['outcome']).parent / 'trial.log').read_text()
            sid = re.search(r'\[agentbay\] session=(\S+)', log).group(1)
            confirmed = next(d for d in session_diagnostic if d['task'] == row['task'])
            assert confirmed['session_get_success'] is False and f'Session {sid} not found' in confirmed['error']
            assert 'AddTestsDirError' in log and not outcome['verifier_stdout_present']
        config = json.loads(Path(row['configuration']).read_text())
        original = copy.deepcopy(config)
        base, _, suffix = row['name'].partition('_environment_refill')
        attempt = int(suffix) + 1 if suffix else 1
        name = base + f'_environment_refill{attempt}'
        config_path = Path(row['configuration']).with_name(name + '.json')
        assert not config_path.exists()
        config['trial_name'] = name
        config['agent']['concurrency_group'] = name
        config['environment']['import_path'] = ENVIRONMENT
        if session_failure:
            config['environment']['kwargs']['manual_release'] = True
        comparison = copy.deepcopy(config)
        comparison['trial_name'] = original['trial_name']
        comparison['agent']['concurrency_group'] = original['agent']['concurrency_group']
        comparison['environment']['import_path'] = original['environment']['import_path']
        comparison['environment']['kwargs'] = original['environment']['kwargs']
        assert comparison == original
        expected_kwargs = dict(original['environment']['kwargs'])
        if session_failure:
            expected_kwargs['manual_release'] = True
        assert config['environment']['kwargs'] == expected_kwargs
        new = copy.deepcopy(next(r for r in manifest['rows'] if r['name'] == row['name']))
        new.update(name=name, configuration=str(config_path),
                   outcome=str(Path(row['outcome']).parent.parent / name / 'outcome.json'),
                   phase='registered', replaces_unscored_attempt=row['name'])
        replacements.append((row, new, config, outcome))
    assert replacements
    tag = 'classic_store_batch_round89_20261013'
    evidence_path = artifacts / f'full80k_{tag}.json'
    queue_backup = artifacts / f'tb21_full80k_queue_round84_20261013.before_{tag}.json'
    manifest_backup = artifacts / f'tb21_full80k_manifest_round84_20261013.before_{tag}.json'
    log_path = ROOT / 'logs' / f'full80k_{tag}_coordinator.log'
    assert not any(p.exists() for p in (evidence_path, queue_backup, manifest_backup, log_path))
    old_pid = queue['pid']
    command = Path(f'/proc/{old_pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    assert 'scripts/tb21_full80k_round84.py --resume' in command
    os.kill(old_pid, signal.SIGTERM)
    for _ in range(50):
        if not process_live(old_pid):
            break
        time.sleep(.1)
    assert not process_live(old_pid)
    queue = json.loads(queue_path.read_text())
    workers = [r['pid'] for r in queue['rows'] if r['phase'] == 'driver_started']
    before_live = {str(pid): process_live(pid) for pid in workers}
    queue_backup.write_bytes(queue_path.read_bytes())
    manifest_backup.write_bytes(manifest_path.read_bytes())
    shutil.copyfile(ROOT / 'scripts/tb21_classic_store_recovery_round89.py',
                    source / 'scripts/tb21_classic_store_recovery_round89.py')
    for old, new, config, outcome in replacements:
        write(Path(new['configuration']), config)
        manifest.setdefault('infrastructure_attempts', []).append(dict(
            task=old['task'], arm=old['arm'], row=old, replacement=new['name'],
            reason=('Original VM confirmed absent; tests upload failed without a grade; retain prior model costs and explicitly release recovery VM.'
                    if old['task'] == 'build-pov-ray' else
                    'Zero model calls; original-image transport failed without a grade; original-image classic-store canary passed.')))
        manifest['rows'] = [new if r['name'] == old['name'] else r for r in manifest['rows']]
        queue['rows'] = [copy.deepcopy(new) if r['name'] == old['name'] else r for r in queue['rows']]
    write(manifest_path, manifest)
    write(queue_path, queue)
    with log_path.open('x') as stream:
        process = subprocess.Popen(['python', 'scripts/tb21_full80k_round84.py', '--resume'],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(2)
    evidence = dict(at=datetime.now(timezone.utc).isoformat(), canary=proof,
        environment_import_path=ENVIRONMENT, configuration_changes=['trial_name', 'agent.concurrency_group', 'environment.import_path', 'environment.kwargs.manual_release for build-pov-ray only'],
        graded_trials_retried=0, old_coordinator_pid=old_pid, new_coordinator_pid=process.pid,
        coordinator_live=process_live(process.pid), worker_live_before=before_live,
        worker_live_after={str(pid): process_live(pid) for pid in workers},
        frozen_agent_source_unchanged={name: (source / name).read_bytes() == data for name, data in before_source.items()},
        replacements=[dict(task=old['task'], arm=old['arm'], old_outcome=old['outcome'], replacement=new)
                      for old, new, _, _ in replacements])
    write(evidence_path, evidence)
    print(json.dumps(dict(evidence=str(evidence_path), replacements=len(replacements), coordinator_pid=process.pid)))


if __name__ == '__main__':
    main()
