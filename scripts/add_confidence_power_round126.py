"""Add a fixed likelihood-based sampling objective; preserve all live trials."""
import json
import os
from pathlib import Path
import shutil
import signal
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from scripts import tb21_execution_branch_round126 as experiment
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_grounded_repair_round73 import write


def main():
    manifest = json.loads(experiment.MANIFEST.read_text())
    queue = json.loads(experiment.QUEUE.read_text())
    assert not any(r['arm'] == 'confidence_power' for r in manifest['rows'])
    proof = json.loads((ROOT / 'artifacts/execution_state_machine_regression_round126_20261015.json').read_text())
    assert any(c['arm'] == 'confidence_power' and c['passed'] for c in proof['cases'])
    source = Path(str(experiment.SOURCE) + '_confidence_power')
    shutil.copytree(manifest['source_snapshot'], source, ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['execution_branch_sampling_round126.py', 'execution_resampling.py']:
        shutil.copyfile(ROOT / 'power_agent' / name, source / 'power_agent' / name)
    shutil.copyfile(ROOT / 'scripts/tb21_execution_branch_round126.py', source / 'scripts/tb21_execution_branch_round126.py')
    write(ROOT / 'artifacts/round126_queue_before_confidence_power_20261015.json', queue)
    os.kill(queue['pid'], signal.SIGTERM)
    from harbor.models.trial.config import TrialConfig
    new_rows = []
    for task in experiment.TASKS:
        old = next(r for r in manifest['rows'] if r['task'] == task and r['arm'] == 'execution_branch')
        name = f'tb21-confidence_power-{task}-{experiment.TAG}'
        config = json.loads(Path(old['configuration']).read_text())
        config['trial_name'] = name
        config['agent']['concurrency_group'] = name
        config['agent']['kwargs'].update(experiment_arm='confidence_power', confidence_power_alpha=1.01,
            probe_program=str(source / 'power_agent/execution_probes_round126.py'))
        assert Path(old['configuration']).exists()
        TrialConfig.model_validate(config)
        path = Path(old['configuration']).with_name(name + '.json')
        write(path, config)
        new_rows.append(dict(old, name=name, arm='confidence_power', configuration=str(path),
            outcome=str(Path(old['outcome']).parent.with_name(name) / 'outcome.json'),
            source_snapshot=str(source), phase='registered'))
    manifest['rows'].extend(new_rows)
    manifest['arms'] = experiment.ARMS
    manifest['method_definitions']['confidence_power'] = 'Same two executed two-turn q0 continuations and common public feedback; weights exp((1.01-1)*sum native full-reply logp). Public scores do not enter these weights.'
    manifest['confidence_power_registration'] = dict(source_snapshot=str(source), alpha=1.01,
        scope='Local finite-pool sequence power preference; not full-trajectory Power-SMC or an RL correctness target.',
        reference='Native T=1 policy conditioned on the common public-feedback history.',
        rationale='Separate a likelihood/sequence-confidence objective from the noisy public-reward objective.',
        adaptation='Added after seeing portfolio public-pass/official-fail results; all tasks are previously inspected development tasks.',
        no_alpha_search=True, no_seed_search=True, prior_methods_and_probes_unchanged=True,
        live_trial_pids_preserved=[r['pid'] for r in queue['rows'] if r.get('pid') and process_live(r['pid'])])
    write(experiment.MANIFEST, manifest)
    queue['rows'].extend(new_rows)
    queue['phase'] = 'confidence_power_ready_for_resume'
    write(experiment.QUEUE, queue)
    print(json.dumps(dict(added=len(new_rows), planned=len(manifest['rows']), preserved_pids=manifest['confidence_power_registration']['live_trial_pids_preserved'])))


if __name__ == '__main__':
    main()
