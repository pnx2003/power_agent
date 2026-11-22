"""Persistent paired pilots and disjoint confirmation for two benchmark methods."""
import copy
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.queue_skills_tuning_round416 import read, write, environment
from scripts.shared_endpoint_actor_reservations import process_live
from power_agent.skills_guarded_recovery_round445 import POLICIES

RUN = ROOT / 'artifacts/main_method_research_round445_20261031'
EIGHT = ROOT / 'artifacts/eight_node_round428_20261030'
AUTO = ROOT / 'artifacts/automationbench_round439_20261031'
PHASE = ROOT / 'artifacts/automationbench_phase_precision_round444_20261031'
PY = str(ROOT / 'artifacts/clawarena_team_env_round305/bin/python')


def spawn(command, log):
    env = environment()
    env.update(AGENTBAY_KEY_IDS='9a2e2d,94825e,f16e72,600b0c,580916,798cc7', AGENTBAY_KEY_SOFT_CAP='64')
    with log.open('a') as stream:
        return subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=stream, start_new_session=True).pid


def rows(folder):
    return {r['task']: r for r in read(folder / 'manifest.json').get('rows', []) if r.get('valid')}


def skills_comparison(candidate, base, static, tasks):
    def stats(data):
        return dict(passed=sum(data[t]['reward'] == 1 for t in tasks),
                    mean=sum(data[t]['reward'] for t in tasks) / len(tasks))
    result = dict(n=len(tasks), candidate=stats(candidate), base=stats(base), static=stats(static))
    c = result['candidate']
    result['improved'] = (c['passed'] > result['static']['passed'] and c['mean'] >= result['static']['mean']
        and c['passed'] >= result['base']['passed'] and c['mean'] >= result['base']['mean'])
    return result


def prepare():
    if (RUN / 'registration.json').exists():
        return read(RUN / 'registration.json')
    RUN.mkdir(parents=True, exist_ok=True)
    jobs = EIGHT / 'skills_adaptation/jobs'
    base_folder = jobs / 'skillsbench_fixed_base_s333'
    static_folder = jobs / 'skillsbench_skills_adapt_static_anchor428_s333'
    base, static = rows(base_folder), rows(static_folder)
    canonical = read(static_folder / 'job.json')['tasks']
    assert canonical == read(base_folder / 'job.json')['tasks']
    available = sorted(base.keys() & static.keys())
    random.Random(445).shuffle(available)
    pilot, confirmation = available[:24], available[24:]
    assert len(pilot) == 24 and len(confirmation) >= 12
    source = RUN / 'source'
    for kind in ['gateway_source', 'terminal_source']:
        target = source / kind
        shutil.copytree(EIGHT / 'source' / kind, target, symlinks=True,
                        ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy2(ROOT / 'power_agent/skills_guarded_recovery_round445.py',
                     target / 'power_agent/skills_guarded_recovery_round445.py')
        with (target / 'power_agent/progress_sampling_round355.py').open('a') as f:
            f.write('\nfrom power_agent.skills_guarded_recovery_round445 import install as _guard445\n'
                    '_guard445(_sys428.modules[__name__])\n')
    gateway = source / 'gateway_source/scripts/research_sampling_gateway_round326.py'
    text = gateway.read_text()
    old = "names = {name:i+1 for i, name in enumerate(JOB['tasks'])}"
    assert old in text
    gateway.write_text(text.replace(old, 'names = ' + repr({name: i + 1 for i, name in enumerate(canonical)})))
    write(RUN / 'canonical_tasks.json', canonical)
    registration = dict(at=time.time(), skills=dict(policies=list(POLICIES), pilot=pilot,
        confirmation=confirmation, full=[t for t in canonical if t not in available],
        canonical_tasks=canonical, base_folder=str(base_folder), static_folder=str(static_folder),
        seed=333, workers_per_candidate=6, max_parallel_candidates=2),
        automation=dict(next_candidates=[dict(name='main_v5', thought=.6, action=0.),
                                        dict(name='main_v6', thought=.8, action=.1)]),
        scoring='First valid outcomes including zero; matched tasks and nominal seed; canonical task-derived seeds fixed.',
        provenance='Exploratory development pilots; freeze candidate before disjoint-task confirmation. Existing controls reused; no best-of retries.')
    write(RUN / 'registration.json', registration)
    return registration


def campaign(policy, phase, tasks):
    folder = RUN / 'skills' / policy / phase
    if not (folder / 'plan.json').exists():
        folder.mkdir(parents=True, exist_ok=True)
        for kind in ['gateway_source', 'terminal_source']:
            (folder / kind).symlink_to(RUN / 'source' / kind)
        original = EIGHT / 'skills_adaptation'
        for name in ['assets', 'inventory.json', 'environment_overrides_round390', 'skills_template.json']:
            (folder / name).symlink_to(original / name)
        plan = read(original / 'plan.json')
        plan['tasks']['skillsbench'] = tasks
        plan.update(method=policy, controls=[], automatic_replication=False)
        write(folder / 'plan.json', plan)
    return folder


def skills_step(reg, state):
    spec = reg['skills']
    base, static = rows(Path(spec['base_folder'])), rows(Path(spec['static_folder']))
    records = state.setdefault('skills', {})
    active = sum(process_live(s.get('pid')) for s in records.values())
    for index, policy in enumerate(spec['policies']):
        record = records.setdefault(policy, dict(phase='pilot', starts=0))
        phase = record['phase']
        if phase in ['rejected', 'confirmed', 'needs_attention']:
            continue
        tasks = spec[phase]
        folder = campaign(policy, phase, tasks)
        scores = rows(folder / 'jobs' / f'skillsbench_{policy}_s333')
        record['completed'] = len(scores)
        record['planned'] = len(tasks)
        if set(tasks) <= scores.keys():
            if phase == 'full':
                record.update(phase='confirmed', full_benchmark_finished=True)
                continue
            result = skills_comparison(scores, base, static, tasks)
            write(folder / 'paired_comparison.json', result)
            record[phase + '_comparison'] = result
            if not result['improved']:
                record['phase'] = 'rejected'
            else:
                record.update(phase='confirmation' if phase == 'pilot' else 'full', starts=0)
                if phase == 'confirmation':
                    record['confirmed_improvement_on_disjoint_tasks'] = True
            continue
        if process_live(record.get('pid')) or active >= spec.get('max_parallel_candidates', 2):
            continue
        if record['starts'] >= 2:
            record['phase'] = 'needs_attention'
            continue
        port = 29510 + index
        endpoint = 'http://109.22.128.' + ('153' if index % 2 == 0 else '154') + ':18600'
        command = [PY, '-u', str(ROOT / 'scripts/run_skills_tuning_round416.py'),
            '--campaign', str(folder), '--policy', policy, '--seed', '333',
            '--endpoint', endpoint, '--gateway-port', str(port), '--concurrency',
            str(spec.get('worker_overrides', {}).get(policy, spec.get('workers_per_candidate', 6))),
            '--profile-family', '445']
        record['pid'] = spawn(command, folder / 'coordinator.log')
        record['starts'] += 1
        active += 1
    combined = {}
    for policy in spec['policies']:
        merged = {}
        for phase in ['pilot', 'confirmation', 'full']:
            folder = RUN / 'skills' / policy / phase / 'jobs' / f'skillsbench_{policy}_s333'
            for task, row in rows(folder).items():
                merged.setdefault(task, dict(reward=row['reward'], phase=phase,
                    attempt_directory=row.get('attempt_directory')))
        combined[policy] = dict(valid=len(merged), planned=81, tasks=merged)
    write(RUN / 'skills_scores.json', combined)


def restart_automation():
    state = read(AUTO / 'status.json')
    if process_live(state.get('pid')):
        os.kill(state['pid'], signal.SIGTERM)
        for _ in range(100):
            if not process_live(state['pid']):
                break
            time.sleep(.05)
        assert not process_live(state['pid'])
    pid = spawn([PY, '-u', str(ROOT / 'scripts/queue_automationbench_round439.py')], AUTO / 'queue.log')
    for _ in range(300):
        if read(AUTO / 'status.json').get('pid') == pid:
            return pid
        if not process_live(pid):
            raise RuntimeError('Automation coordinator exited during handoff')
        time.sleep(.1)
    raise RuntimeError('Automation coordinator did not publish its handoff')


def automation_step(reg, state):
    q = read(AUTO / 'registration.json')
    record = state.setdefault('automation', {})
    decision = read(PHASE / 'decision.json')
    if not decision:
        return
    winner = record.get('diagnostic_candidate') or decision.get('winner')
    if winner:
        arm = next(a for a in q['arms'] if a['name'] == winner)
        baseline = next(a for a in q['arms'] if a['name'] == 'base')
        scores = {t['name']: t for t in read(Path(arm['folder']) / 'selected_results.json').get('tasks', [])}
        base = {t['name']: t for t in read(Path(baseline['folder']) / 'selected_results.json').get('tasks', [])}
        tasks = q['confirmation_tasks445']
        if not set(tasks) <= scores.keys() & base.keys():
            record.update(phase='confirmation', winner=winner,
                          completed=sum(t in scores for t in tasks), planned=len(tasks))
            return
        from scripts.monitor_automation_pilots_round444 import compare, qualifies
        result = compare(base, scores, tasks)
        combined = compare(base, scores, arm['smoke_tasks'] + tasks)
        write(RUN / 'automation_confirmation.json', dict(winner=winner, combined=combined, **result))
        if qualifies(result) and qualifies(combined):
            arm.update(tasks=q['tasks'], full_launch_generation=2)
            record.update(phase='confirmed_full_running', winner=winner,
                          confirmation=result, confirmed_improvement_on_disjoint_tasks=True)
            write(AUTO / 'registration.json', q)
            if not process_live(read(AUTO / 'status.json').get('pid')):
                record['controller_pid'] = restart_automation()
            return
        arm.update(paused=True, pilot_gate='confirmation_rejected')
        write(AUTO / 'registration.json', q)
        record['confirmation_rejected'] = winner
    if record.get('next_bank_launched'):
        # A partial-score signal can justify a separate diagnostic experiment,
        # while the failed strict-accuracy pilot remains rejected and recorded.
        signals = [(name, result) for name, result in decision.get('summaries', {}).items()
            if result['candidate_mean'] >= result['base_mean'] + .02
            and result['candidate_passed'] >= result['base_passed'] - 1]
        if signals and not record.get('diagnostic_candidate'):
            name, result = max(signals, key=lambda item: item[1]['candidate_mean'])
            arm = next(a for a in q['arms'] if a['name'] == name)
            arm.update(paused=False, pilot_gate='diagnostic_confirmation',
                       tasks=arm['smoke_tasks'] + q['confirmation_tasks445'])
            q['primary_main'] = name
            write(AUTO / 'registration.json', q)
            record.update(phase='diagnostic_confirmation', diagnostic_candidate=name,
                          diagnostic_basis=result, pilot_accuracy_gate_passed=False)
            if not process_live(read(AUTO / 'status.json').get('pid')):
                record['controller_pid'] = restart_automation()
            return
        record['phase'] = 'needs_new_hypothesis'
        return
    # A second, predeclared pair is launched only after the first pair fails.
    template = next(a for a in q['arms'] if a['name'] == 'main_v3')
    for index, candidate in enumerate(reg['automation']['next_candidates']):
        folder = RUN / 'automation' / candidate['name']
        folder.mkdir(parents=True, exist_ok=True)
        job = copy.deepcopy(read(Path(template['folder']) / 'job.json'))
        job.update(id='automationbench_' + candidate['name'] + '_s111', policy=candidate['name'] + '_precision445')
        job['automation_phase_precision'].update(thought_temperature=candidate['thought'], action_temperature=candidate['action'])
        job['progress_profile'].update(thought_temperature=candidate['thought'], action_temperature=candidate['action'])
        write(folder / 'job.json', job)
        q['arms'].append(dict(name=candidate['name'], policy=job['policy'], folder=str(folder),
            port=29405 + index, smoke_tasks=template['smoke_tasks'], pilot_concurrency=24,
            pilot_gate='pending', pilot_family='phase_precision444'))
    write(AUTO / 'registration.json', q)
    write(RUN / 'automation_previous_decision.json', decision)
    (PHASE / 'decision.json').unlink()
    record.update(phase='next_pilot_bank', next_bank_launched=True, controller_pid=restart_automation())
    record['monitor_pid'] = spawn([PY, '-u', str(ROOT / 'scripts/monitor_automation_pilots_round444.py')], PHASE / 'monitor.log')


def run():
    reg = prepare()
    with (RUN / 'research.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = read(RUN / 'status.json')
        while True:
            skills_step(reg, state)
            if state.get('automation', {}).get('phase') != 'confirmed_full_running':
                automation_step(reg, state)
            state.update(at=time.time(), pid=os.getpid(), phase='researching')
            write(RUN / 'status.json', state)
            time.sleep(30)


if __name__ == '__main__':
    if '--prepare' in sys.argv:
        print(json.dumps(prepare(), ensure_ascii=False))
    else:
        run()
