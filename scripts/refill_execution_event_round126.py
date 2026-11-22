"""Replace two ungraded controller failures; keep the live feedback control."""
import json
from pathlib import Path
import shutil
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from scripts import tb21_execution_branch_round126 as experiment
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_grounded_repair_round73 import write


def main():
    manifest = json.loads(experiment.MANIFEST.read_text())
    queue = json.loads(experiment.QUEUE.read_text())
    assert not process_live(queue['pid'])
    assert json.loads((ROOT / 'artifacts/execution_state_machine_regression_round126_20261015.json').read_text())['passed']
    source = Path(str(experiment.SOURCE) + '_event_fix3')
    shutil.copytree(manifest['source_snapshot'], source, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(ROOT / 'power_agent/execution_branch_sampling_round126.py', source / 'power_agent/execution_branch_sampling_round126.py')
    shutil.copyfile(ROOT / 'scripts/tb21_execution_branch_round126.py', source / 'scripts/tb21_execution_branch_round126.py')
    replacements = []
    for i, old in enumerate(list(manifest['rows'])):
        queued = next(r for r in queue['rows'] if r['name'] == old['name'])
        if old['task'] != 'portfolio-optimization':
            assert queued['phase'] == 'registered'
            manifest['rows'][i]['source_snapshot'] = str(source)
            queued['source_snapshot'] = str(source)
            continue
        if old['arm'] == 'public_feedback':
            continue
        outcome = json.loads(Path(old['outcome']).read_text())
        assert outcome['cleanup_complete'] and outcome.get('raw_reward') is None
        assert "multiple values for argument 'event'" in outcome['original_exception']['exception_message']
        manifest['implementation_attempts'].append(dict(old,
            reason='Controller event-index keyword collided with event logger argument; no official score.',
            physical_RPC=outcome['physical_RPC'], cleanup_complete=True, unknown_final_usage_requests=0))
        new = dict(old)
        new['name'] += '_event_fix3'
        new['source_snapshot'] = str(source)
        config = json.loads(Path(old['configuration']).read_text())
        config['trial_name'] = new['name']
        config['agent']['concurrency_group'] = new['name']
        path = Path(old['configuration']).with_name(new['name'] + '.json')
        write(path, config)
        new.update(configuration=str(path), outcome=str(Path(old['outcome']).parent.with_name(new['name']) / 'outcome.json'), phase='registered')
        manifest['rows'][i] = new
        queue['rows'][queue['rows'].index(queued)] = new
        replacements.append(dict(old=old['name'], new=new['name']))
    manifest['source_snapshot'] = str(source)
    manifest['implementation_fix3'] = dict(source_snapshot=str(source), replacements=replacements,
        change='Rename branch event counter metadata; sampling, probes and budgets unchanged.',
        live_feedback_control_preserved=True, official_scored_trials_repeated=0)
    write(experiment.MANIFEST, manifest)
    queue['phase'] = 'event_fix3_ready_for_resume'
    write(experiment.QUEUE, queue)
    print(json.dumps(dict(replaced=len(replacements), original_feedback_pid=next(r['pid'] for r in queue['rows'] if r['task']=='portfolio-optimization' and r['arm']=='public_feedback'))))


if __name__ == '__main__':
    main()
