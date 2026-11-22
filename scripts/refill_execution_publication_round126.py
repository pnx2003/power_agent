"""Register the corrected publication interface and unchanged-image relay."""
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
    source = Path(str(experiment.SOURCE) + '_publication_fix2')
    assert not source.exists()
    shutil.copytree(experiment.SOURCE, source, ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['execution_branch_sampling_round126.py', 'execution_probes_round126.py',
                 'execution_resampling.py', 'execution_archive_environment_round126.py']:
        shutil.copyfile(ROOT / 'power_agent' / name, source / 'power_agent' / name)
    shutil.copyfile(ROOT / 'scripts/tb21_execution_branch_round126.py', source / 'scripts/tb21_execution_branch_round126.py')
    previous = list(manifest['rows'])
    for old in previous:
        outcome = json.loads(Path(old['outcome']).read_text())
        assert outcome['phase'] == 'terminal' and outcome['cleanup_complete'] and outcome.get('raw_reward') is None
        assert not process_live(next(r['pid'] for r in queue['rows'] if r['name'] == old['name']))
        stats = outcome.get('physical_RPC', {})
        manifest.setdefault('implementation_attempts', []).append(dict(old,
            reason=(outcome.get('original_exception') or {}).get('exception_message') or
                   'Stopped before model generation to correct confirmed publication-interface failure.',
            physical_RPC=stats, cleanup_complete=True,
            unknown_final_usage_requests=stats.get('requests', 0) - stats.get('responses', 0)))
    relay = ROOT / 'artifacts/terminal_bench_image_relay_round126_20261015'
    aliases = dict(zip(experiment.TASKS, ['merger', 'pytorch', 'portfolio']))
    published = {'multi-source-data-merger': 'alexgshaw/multi-source-data-merger:20251031',
                 'pytorch-model-recovery': 'alexgshaw/pytorch-model-recovery:20260430',
                 'portfolio-optimization': 'alexgshaw/portfolio-optimization:20251031'}
    rows = []
    from harbor.models.trial.config import TrialConfig
    for task in experiment.TASKS:
        for arm in experiment.ARMS:
            template_arm = 'execution_branch' if arm == 'execution_best2' else arm
            old = next(r for r in previous if r['task'] == task and r['arm'] == template_arm)
            config = json.loads(Path(old['configuration']).read_text())
            name = f'tb21-{arm}-{task}-{experiment.TAG}_publication_fix2'
            config['trial_name'] = name
            config['agent']['concurrency_group'] = name
            kwargs = config['agent']['kwargs']
            kwargs.update(experiment_arm=arm, probe_program=str(source / 'power_agent/execution_probes_round126.py'))
            config['environment']['import_path'] = 'power_agent.execution_archive_environment_round126:ExecutionArchiveEnvironment'
            config['environment']['kwargs'].update(original_archive=str(relay / (aliases[task] + '-original.tar')),
                original_published_image='registry-1.docker.io/' + published[task])
            TrialConfig.model_validate(config)
            path = Path(old['configuration']).with_name(name + '.json')
            write(path, config)
            rows.append(dict(old, name=name, arm=arm, source_snapshot=str(source), phase='registered',
                pool='full' if arm == 'public_feedback' else 'validation',
                configuration=str(path), outcome=str(Path(old['outcome']).parent.with_name(name) / 'outcome.json'),
                archive_ready_file=str(relay / (aliases[task] + '-ready.json'))))
    manifest.update(rows=rows, arms=experiment.ARMS, source_snapshot=str(source),
        first_task_mechanical_admission=True, first_task_admission_task='portfolio-optimization',
        implementation_fix2=dict(source_snapshot=str(source),
            changes=['Publish each selected response with its exact sampled public-feedback prompt.',
                     'Import the same published Docker image via an original-tag archive.',
                     'Compare executed argmax against executed stochastic resampling and one-path feedback.'],
            old_attempts_retained=True, official_scored_trials_repeated=0,
            success_reward_not_used_for_mechanical_admission=True))
    write(experiment.MANIFEST, manifest)
    queue.update(rows=rows, phase='publication_fix2_ready_for_resume')
    write(experiment.QUEUE, queue)
    print(json.dumps(dict(registered=len(rows), preserved_attempts=len(manifest['implementation_attempts']),
        first_mechanical_task='portfolio-optimization', source=str(source)), indent=2))


if __name__ == '__main__':
    main()
