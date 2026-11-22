"""Retain interrupted implementation attempts and replace the affected cells."""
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
    source = Path(str(experiment.SOURCE) + '_probe_json_fix1')
    manifest = json.loads(experiment.MANIFEST.read_text())
    queue = json.loads(experiment.QUEUE.read_text())
    assert not process_live(queue['pid'])
    assert not source.exists()
    shutil.copytree(experiment.SOURCE, source, ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['execution_probes_round126.py', 'execution_branch_sampling_round126.py']:
        shutil.copyfile(ROOT / 'power_agent' / name, source / 'power_agent' / name)
    shutil.copyfile(ROOT / 'scripts/tb21_execution_branch_round126.py', source / 'scripts/tb21_execution_branch_round126.py')
    changed = []
    for i, old in enumerate(list(manifest['rows'])):
        if old['task'] != 'portfolio-optimization':
            manifest['rows'][i]['source_snapshot'] = str(experiment.SOURCE)
            continue
        outcome = json.loads(Path(old['outcome']).read_text())
        assert outcome['phase'] == 'terminal' and outcome['cleanup_complete']
        prior = next(r for r in queue['rows'] if r['name'] == old['name'])
        assert not process_live(prior['pid'])
        assert outcome.get('raw_reward') is None
        manifest.setdefault('implementation_attempts', []).append(dict(old,
            reason='NumPy boolean serialization failure in public probe; interrupted before official score.',
            physical_RPC=outcome['physical_RPC'], cleanup_complete=True,
            unknown_final_usage_requests=outcome['physical_RPC']['requests'] - outcome['physical_RPC']['responses']))
        new = dict(old)
        new['name'] += '_probe_json_fix1'
        new['source_snapshot'] = str(source)
        config = json.loads(Path(old['configuration']).read_text())
        config['trial_name'] = new['name']
        config['agent']['concurrency_group'] = new['name']
        config['agent']['kwargs']['probe_program'] = str(source / 'power_agent/execution_probes_round126.py')
        path = Path(old['configuration']).with_name(new['name'] + '.json')
        from harbor.models.trial.config import TrialConfig
        TrialConfig.model_validate(config)
        write(path, config)
        new.update(configuration=str(path), outcome=str(Path(old['outcome']).parent.with_name(new['name']) / 'outcome.json'), phase='registered')
        manifest['rows'][i] = new
        queue['rows'][queue['rows'].index(prior)] = new
        changed.append(dict(old=old['name'], new=new['name']))
    manifest['implementation_fix1'] = dict(changed_cells=changed, source_snapshot=str(source),
        changes=['Convert numeric comparison booleans before JSON encoding.',
                 'Invalid probe transport/serialization is unknown, not negative semantic evidence.',
                 'Use preserved portfolio baseline for reference; editing baseline itself is not an extra task violation.'],
        model_and_sampling_parameters_unchanged=True, no_official_scored_trial_repeated=True)
    write(experiment.MANIFEST, manifest)
    queue['phase'] = 'implementation_fix_ready_for_resume'
    write(experiment.QUEUE, queue)
    print(json.dumps(dict(replaced=changed, preserved_workers=[r['pid'] for r in queue['rows'] if 'pid' in r]), indent=2))


if __name__ == '__main__':
    main()
