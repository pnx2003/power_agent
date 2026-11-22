"""Complete audio coverage of historical full Claw mechanism comparisons."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import queue_eight_node_round428 as queue
from scripts.switch_skills_images_round430 import terminate

POLICIES = ['typed_adaptive_stall', 'typed_no_loop', 'ablate_adaptive_strength',
            'ablate_precision_action', 'fixed_explore', 'action_presence0', 'fixed_t080_p050']


def main():
    out = ROOT / 'artifacts/claw_audio_inventory_round437_20261031'
    out.mkdir(exist_ok=True)
    registration = queue.tuning.read(queue.RUN / 'registration.json')
    if any(j['kind'] == 'audio437' for j in registration['jobs']):
        raise SystemExit('Historical audio gaps already registered; do not duplicate.')
    campaign = ROOT / 'artifacts/completion_rebalance_round433_20261031/audio_campaign'
    tasks = queue.tuning.read(campaign / 'plan.json')['tasks']['clawarena']
    original = queue.tuning.read(ROOT / 'artifacts/clawarena_phase_exploration_round367_20261025/report.json')
    snapshot = dict(at=time.time(), non_audio_scenarios=19, audio_scenarios=len(tasks),
        rounds_per_audio_group=131, historical_profiles=original['profiles'],
        already_registered_audio_component_groups=5,
        missing_historical_mechanism_and_control_policies=POLICIES,
        missing_audio_scenario_runs=len(POLICIES) * len(tasks),
        scope='Frozen full-scope mechanisms and their paired controls; pilot-only searches '
              'and separate third-party baselines are not component ablations.',
        original_non_audio_results_retained=True, glm_ablation_expansion=False)
    queue.tuning.write(out / 'inventory.json', snapshot)
    jobs = []
    for index, (policy, role) in enumerate(zip(POLICIES, ['140', '153', 'local', '169', '147', '168', '154'])):
        jobs.append(dict(id=f'audio_{policy}_s111', benchmark='clawarena', policy=policy,
            seed=111, tasks=len(tasks), campaign=str(campaign),
            folder=str(campaign / 'jobs' / f'clawarena_{policy}_s111'),
            kind='audio437', role=role, workers=12, required=True, tier=0,
            port=29300 + index, max_starts=1,
            purpose='Missing21 audio scenarios only; same frozen original policy and shared Gemma pool.'))
    state = queue.tuning.read(queue.RUN / 'status.json')
    supervisor = queue.tuning.read(queue.RUN / 'supervisor.json')
    terminate(supervisor['pid'])
    terminate(state['pid'])
    for _ in range(100):
        if not queue.old.process_live(state['pid']):
            break
        time.sleep(.05)
    registration = queue.tuning.read(queue.RUN / 'registration.json')
    registration['jobs'].extend(jobs)
    queue.tuning.write(queue.RUN / 'registration.json', registration)
    queue.configure_capacity(registration)
    with (queue.RUN / 'supervisor.log').open('a') as log:
        child = subprocess.Popen([str(queue.tuning.PYTHON), '-u',
            str(ROOT / 'scripts/supervise_eight_node_round428.py')], cwd=ROOT,
            env=queue.tuning.environment(), stdin=subprocess.DEVNULL,
            stdout=log, stderr=log, start_new_session=True)
    receipt = dict(at=time.time(), supervisor_pid=child.pid, added_audio_groups=len(jobs),
        added_scenario_runs=len(jobs) * len(tasks), added_question_rounds=len(jobs) * 131,
        existing_workers_preserved=True, shared_physical_cap_per_host=12)
    queue.tuning.write(out / 'launch.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
