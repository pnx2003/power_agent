"""Drain duplicate controls and admit missing audio ablations and TB tails."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import queue_eight_node_round428 as queue
from scripts.switch_skills_images_round430 import plan, terminate

RUN = ROOT / 'artifacts/completion_rebalance_round433_20261031'
DUPLICATES = {'skillsbench_fixed_base_s333', 'skillsbench_fixed_explore_s333',
              'skillsbench_skills_adapt_static_anchor428_s333', 'skills_anchor_static_anchor417'}


def main():
    RUN.mkdir(exist_ok=True)
    if (RUN / 'applied.json').exists():
        raise SystemExit('Already applied; inspect applied.json before changing the schedule.')
    status, handoffs = plan(29000)
    handoffs = [r for r in handoffs if r['id'] in DUPLICATES]
    registration = queue.tuning.read(queue.RUN / 'registration.json')
    queue.tuning.write(RUN / 'registration_before.json', registration)
    queue.tuning.write(RUN / 'handoff_plan.json', handoffs)
    # Stop only the dispatcher; detached official task processes continue.
    supervisor = queue.tuning.read(queue.RUN / 'supervisor.json')
    terminate(supervisor['pid'])
    terminate(status['pid'])
    for _ in range(100):
        if not queue.old.process_live(status['pid']):
            break
        time.sleep(.05)
    for job in registration['jobs']:
        if job['id'] in DUPLICATES:
            job.update(required=False, observe_only=True, deferred_duplicate=True,
                       scheduling_reason='Reuse historical controls; no new seeds before missing ablations.')
        if job['benchmark'] == 'terminalbench' and job['required'] and job['kind'] == 'registered':
            job.update(max_starts=2, workers=4)
    base = next(j for j in registration['jobs'] if j['id'] == 'skillsbench_fixed_base_s111')
    registration['jobs'].append(dict(id='historical_base_coverage433', policy='historical_base_coverage433',
        seed=111, tasks=81, folder=base['folder'], campaign=registration['jobs'][0]['campaign'],
        benchmark='skillsbench', kind='historical_base433', role='local', workers=0,
        required=True, tier=0, observe_only=True))
    audio_registration = queue.tuning.read(ROOT / 'artifacts/mixed_audio_round422_20261030/registration.json')
    reference = Path(audio_registration['roles']['147']['campaign'])
    campaign = RUN / 'audio_campaign'
    campaign.mkdir(exist_ok=True)
    for name in ['gateway_source', 'terminal_source']:
        (campaign / name).symlink_to(queue.RUN / 'source' / name)
    for name in ['assets', 'inventory.json']:
        (campaign / name).symlink_to(reference / name)
    shutil.copytree(reference / 'claw_template', campaign / 'claw_template')
    audio_plan = queue.tuning.read(reference / 'plan.json')
    audio_plan['tasks']['clawarena'] = audio_registration['audio_scenarios']
    queue.tuning.write(campaign / 'plan.json', audio_plan)
    queue.tuning.write(campaign / 'transport_ready_round404.json', dict(
        infrastructure_and_sampling_source=str(queue.RUN / 'source'),
        audio_template=str(reference / 'claw_template'), sources_already_prepared=True))
    from power_agent.main_experiment_components_round404 import MODES
    for index, (mode, role) in enumerate(zip(MODES, ['169', '147', '168', '154', '155'])):
        policy = f'ablate_claw_{mode}404'
        registration['jobs'].append(dict(id=f'audio_{policy}_s111', benchmark='clawarena',
            policy=policy, seed=111, tasks=len(audio_registration['audio_scenarios']),
            folder=str(campaign / 'jobs' / f'clawarena_{policy}_s111'), campaign=str(campaign),
            kind='audio433', role=role, workers=4, required=True, tier=0,
            port=29100 + index, max_starts=1,
            scope='All21 official audio scenarios; same Gemma audio pool as completed main/base.'))
    registration['rebalance433'] = dict(at=time.time(), duplicate_controls_draining=sorted(DUPLICATES),
        audio_ablation_groups=5, audio_scenarios_per_group=len(audio_registration['audio_scenarios']),
        historical_results_and_scores_unchanged=True, no_parameter_change_based_on_test_scores=True)
    queue.tuning.write(queue.RUN / 'registration.json', registration)
    jobs = {j['id']: j for j in registration['jobs']}
    # Reload admission logic while adopting existing VM sessions and trial launches.
    for row in handoffs:
        job = jobs[row['id']]
        folder = Path(job['folder'])
        queue.tuning.write(folder / 'stop_new_tasks_round433.json', dict(at=time.time(),
            reason=job['scheduling_reason'], preserve_inflight=True))
        target = Path(job['campaign']) / 'gateway_source/scripts'
        for name in ['run_skillsbench_corrected_round312.py', 'run_skillsbench_retry_round315.py']:
            text = (ROOT / 'scripts' / name).read_text()
            text = text.replace('sys.path.insert(0,str(ROOT))',
                'sys.path.insert(0,str(Path(__file__).resolve().parents[1]))')
            (target / name).write_text(text)
        terminate(row['active']['pid'])
        for pid in row['retry_pids']:
            terminate(pid)
        time.sleep(.2)
        command = queue.command(job, row['active']['endpoint'])
        command[command.index('--gateway-port') + 1] = str(row['port'])
        with (RUN / (row['id'] + '.log')).open('a') as log:
            child = subprocess.Popen(command, cwd=ROOT, env=queue.tuning.environment(),
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        status['active'][row['id']]['pid'] = child.pid
        queue.tuning.write(queue.RUN / 'status.json', status)
        print('DRAIN', row['id'], child.pid, 'retain', len(row['protected_workers']), flush=True)
    queue.configure_capacity(registration)
    with (queue.RUN / 'supervisor.log').open('a') as log:
        guard = subprocess.Popen([str(queue.tuning.PYTHON), '-u',
            str(ROOT / 'scripts/supervise_eight_node_round428.py')], cwd=ROOT,
            env=queue.tuning.environment(), stdin=subprocess.DEVNULL,
            stdout=log, stderr=log, start_new_session=True)
    receipt = dict(at=time.time(), supervisor_pid=guard.pid,
        duplicate_groups_draining=len(handoffs), in_flight_workers_retained=sum(
            len(r['protected_workers']) for r in handoffs), registered_audio_groups=5,
        registered_audio_scenario_runs=5 * len(audio_registration['audio_scenarios']),
        registered_tb_tail_resumes=5)
    queue.tuning.write(RUN / 'applied.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
