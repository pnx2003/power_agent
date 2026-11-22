"""Register one development candidate; reuse existing paired controls."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import queue_eight_node_round428 as queue
from scripts.switch_skills_images_round430 import terminate
from power_agent.skills_mild_recovery_round435 import CANDIDATE


def main():
    run = ROOT / 'artifacts/skills_mild_development_round435_20261031'
    run.mkdir(exist_ok=True)
    campaign = run / 'campaign'
    campaign.mkdir(exist_ok=True)
    job_id = f'skillsbench_{CANDIDATE}_s333'
    registration = queue.tuning.read(queue.RUN / 'registration.json')
    if any(j['id'] == job_id for j in registration['jobs']):
        raise SystemExit('Candidate already registered; keep existing attempts.')
    for name in ['gateway_source', 'terminal_source']:
        shutil.copytree(queue.RUN / 'source' / name, campaign / name,
            symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
        package = campaign / name / 'power_agent'
        shutil.copyfile(ROOT / 'power_agent/skills_mild_recovery_round435.py',
                        package / 'skills_mild_recovery_round435.py')
        with (package / 'progress_sampling_round355.py').open('a') as stream:
            stream.write('\nfrom power_agent.skills_mild_recovery_round435 import install as _mild435\n'
                         '_mild435(_sys428.modules[__name__])\n')
    source = queue.RUN / 'skills_adaptation'
    for name in ['assets', 'inventory.json', 'environment_overrides_round390', 'skills_template.json']:
        (campaign / name).symlink_to(source / name)
    development = queue.tuning.read(queue.tuning.RUN / 'registration.json')['development_tasks']
    plan = queue.tuning.read(source / 'plan.json')
    plan['tasks']['skillsbench'] = development
    plan.update(method=CANDIDATE, controls=[], automatic_replication=False,
        selection='Exploratory development only. Reuse old seed333 task-paired main/static/ablations; '
                  'freeze before fresh-seed confirmation; no promise of beating every ablation.')
    queue.tuning.write(campaign / 'plan.json', plan)
    queue.tuning.write(run / 'registration.json', dict(at=time.time(), policy=CANDIDATE,
        tasks=development, seed=333, normal_temperature=.6, normal_presence=0.,
        recovery_temperature='.6 + .4 * public_error_pressure',
        recovery_presence='.5 * public_error_pressure', recovery_window=2,
        action_parameters_unchanged=True, verifier_and_budgets_unchanged=True,
        new_base_trials=0, original_main_results_unchanged=True))
    job = dict(id=job_id, benchmark='skillsbench', policy=CANDIDATE, seed=333,
        tasks=len(development), folder=str(campaign / 'jobs' / job_id), campaign=str(campaign),
        kind='development435', role='140', workers=12, required=True, tier=1,
        port=29235, max_starts=1, exploratory=True)
    # Restart only the dispatcher so it loads the candidate command; all live
    # gateway, benchmark and VM workers remain untouched.
    state = queue.tuning.read(queue.RUN / 'status.json')
    guard = queue.tuning.read(queue.RUN / 'supervisor.json')
    terminate(guard['pid'])
    terminate(state['pid'])
    for _ in range(100):
        if not queue.old.process_live(state['pid']):
            break
        time.sleep(.05)
    registration = queue.tuning.read(queue.RUN / 'registration.json')
    registration['jobs'].append(job)
    queue.tuning.write(queue.RUN / 'registration.json', registration)
    queue.configure_capacity(registration)
    with (queue.RUN / 'supervisor.log').open('a') as log:
        child = subprocess.Popen([str(queue.tuning.PYTHON), '-u',
            str(ROOT / 'scripts/supervise_eight_node_round428.py')], cwd=ROOT,
            env=queue.tuning.environment(), stdin=subprocess.DEVNULL,
            stdout=log, stderr=log, start_new_session=True)
    queue.tuning.write(run / 'launch.json', dict(at=time.time(), supervisor_pid=child.pid,
        registered_job=job, existing_trials_retained=True))
    print(json.dumps(dict(candidate=CANDIDATE, tasks=len(development), workers=12, supervisor=child.pid)))


if __name__ == '__main__':
    main()
