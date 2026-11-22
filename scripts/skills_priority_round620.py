"""Complete the Skills seed roster and compare bounded decoding refinements."""
import copy
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from scripts import prepare_fcd_refinement_round614 as prep
from scripts.analyze_evidence_round593 import score_rows, paired
from scripts.queue_evidence_round593 import read, write, alive

R, P = prep.R, prep.P
D = P / 'skills_priority_round620_20261117'
PY = R / 'artifacts/clawarena_team_env_round305/bin/python'
C = P / 'fcd_claw_priority_round616_20261117'


def originals():
    paths = {
        0: ['seed0_round605/jobs/skills_fcd_s0_round605', 'seed0_round605/jobs/skills_base_s0_round605'],
        111: ['skills_seed111_full599/jobs/skills_fcd_s111_round599', 'skills_seed111_full599/jobs/skills_base_s111_round599'],
        333: ['jobs/skills_fcd_s333', 'jobs/skills_matched_static_s333'],
        222: ['jobs/skills_fcd_s222', 'jobs/skills_matched_static_s222'],
        444: ['jobs/skills_fcd_s444', 'jobs/skills_matched_static_s444'],
        555: ['additional_seed555_round601/jobs/skills_fcd_s555_round601', 'additional_seed555_round601/jobs/skills_base_s555_round601'],
        2026: ['extra_seed612/jobs/skills_fcd_s2026_round612', 'extra_seed612/jobs/skills_base_s2026_round612'],
    }
    return {seed: dict(zip(['fcd', 'base'], [P / x for x in paths])) for seed, paths in paths.items()}


def record(folder, stage, variant, priority):
    j = read(folder / 'job.json')
    return dict(id=j['id'], folder=str(folder), spec=str(folder/'job.json'), benchmark='skillsbench',
                seed=j['seed'], stage=stage, variant=variant, priority=priority, planned=len(j['tasks']))


def prepare():
    if (D/'protocol.json').exists():
        return
    D.mkdir(parents=True, exist_ok=True)
    prep.D = D
    jobs = []
    for seed, arms in originals().items():
        for arm, folder in arms.items():
            jobs.append(record(folder, 'completion', arm, {2026: 0, 444: 1, 222: 3, 555: 5}.get(seed, 0)))
    old = P/'fcd_refinement_round614/jobs'
    for variant in ['base', 'current', 'mild_window1']:
        jobs.append(record(old/f'skills_{variant}_dev_s1717_round614', 'development', variant, 2))
    template = originals()[111]['fcd']
    tasks = read(old/'skills_current_dev_s1717_round614/job.json')['tasks']
    config = copy.deepcopy(read(template/'job.json')['skills509'])
    config.update(delta=.30, presence=.15, window=1, action_cooling=0., single_call_recovery532=True)
    new = prep.clone(template, 'skills_coupled_mild_dev_s1717_round620', 1717, 19920, tasks,
                     dict(skills509=config, concurrency=2, live_trial_limit=2, per_backend_live_trial_limit=2,
                          environment_preparation_limit=2))
    jobs.append(record(Path(new['folder']), 'development', 'coupled_mild', 2))
    write(D/'registration.json', dict(jobs=jobs))
    write(D/'protocol.json', dict(at=time.time(), window=read(C/'window.json'), development_seed=1717,
        tasks=tasks, task_selection='Reuse the original twelve evenly spaced tasks, without outcome-based exclusions.',
        candidates=['mild_window1', 'coupled_mild'], candidate_config=config, confirmation_seeds=[0,111,333],
        selection='All four development arms must finish. Promote one candidate only if strictly above both Base and incumbent; freeze before full three-seed confirmation.',
        preservation='Reuse all valid original results including zeros. Retry only unresolved outcomes; retain all attempt history.',
        budget='Same model, prompts, tools, tests, official rewards, and per-task time/token limits. Only decoding parameters differ.',
        interpretation='Development evidence; historic task exposure limits independence. Missing tasks are not zero or complete. No guarantee of positive gain or interval.',
        scheduling='Up to six Skills jobs with two workers each, sharing the existing twelve-request inference pool. Existing Claw runs continue.',
        deadline='Use the existing campaign deadline; do not extend it.'))


def audit(jobs):
    seeds = []
    for seed, arms in originals().items():
        values = {arm: score_rows(dict(folder=str(folder), benchmark='skillsbench')) for arm, folder in arms.items()}
        shared = sorted(set(values['fcd']) & set(values['base']))
        means = {arm: sum(values[arm][t][0] for t in shared)/len(shared) if shared else None for arm in arms}
        differences = [(t, values['fcd'][t][0]-values['base'][t][0]) for t in shared]
        seeds.append(dict(seed=seed, fcd_completed=len(values['fcd']), base_completed=len(values['base']), planned=81,
            paired_tasks=len(shared), paired_fcd=means['fcd'], paired_base=means['base'],
            delta=means['fcd']-means['base'] if shared else None,
            wins=sum(d>0 for _,d in differences), losses=sum(d<0 for _,d in differences),
            regressions=sorted([dict(task=t, delta=d) for t,d in differences if d<0], key=lambda x:x['delta']),
            missing={arm: sorted(set(read(folder/'job.json')['tasks'])-set(values[arm])) for arm,folder in arms.items()}))
    write(D/'seed_audit.json', dict(at=time.time(), seeds=seeds))
    development=[]
    for j in jobs:
        if j['stage']=='development':
            values=score_rows(j)
            development.append(dict(variant=j['variant'], completed=len(values), planned=j['planned'],
                observed_score=sum(x[0] for x in values.values())/len(values) if values else None,
                complete=len(values)==j['planned']))
    confirmation=[j for j in jobs if j['stage']=='confirmation']
    complete=bool(confirmation) and all(len(score_rows(j))==j['planned'] for j in confirmation)
    result=None
    if complete:
        result=paired({j['seed']:score_rows(j) for j in confirmation},
            {j['seed']:score_rows(dict(folder=str(originals()[j['seed']]['base']), benchmark='skillsbench')) for j in confirmation})
    write(D/'candidate_results.json',dict(at=time.time(),development=development,
        partial_scores_comparable=False, confirmation_complete=complete, comparison=result))


def evaluate(jobs):
    if (D/'decision.json').exists():
        return
    dev = [j for j in jobs if j['stage']=='development']
    values = {j['variant']: score_rows(j) for j in dev}
    if any(len(values[j['variant']]) != j['planned'] for j in dev):
        return
    means = {k:sum(x[0] for x in v.values())/len(v) for k,v in values.items()}
    winner = max(['mild_window1', 'coupled_mild'], key=lambda k:means[k])
    qualifies = means[winner] > max(means['base'], means['current'])
    write(D/'decision.json', dict(at=time.time(), means=means, winner=winner,
          status='frozen_for_confirmation' if qualifies else 'no_development_improvement'))
    if qualifies:
        config = read(Path(next(j['spec'] for j in dev if j['variant']==winner)))['skills509']
        prep.D = D
        for index, seed in enumerate([0,111,333]):
            j = prep.clone(originals()[seed]['fcd'], f'skills_{winner}_confirm_s{seed}_round620', seed, 19930+index,
                changes=dict(skills509=config, concurrency=2, live_trial_limit=2, per_backend_live_trial_limit=2, environment_preparation_limit=2))
            jobs.append(record(Path(j['folder']), 'confirmation', winner, 0))
        write(D/'registration.json', dict(jobs=jobs))


def reopen(j):
    folder = Path(j['folder'])
    # The coordinator lock proves no other benchmark coordinator owns this manifest.
    with (folder/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest = read(folder/'manifest.json')
        repaired = []
        for row in manifest.get('rows', []):
            if not row.get('valid'):
                repaired.append(dict(task=row['task'], previous_phase=row['phase'], previous_error=row.get('error')))
                row.update(phase='queued', attempt_limit=len(row.get('attempts', []))+2, error=None)
        if manifest:
            write(folder/'manifest.json', manifest)
        spec = read(Path(j['spec']))
        spec.update(concurrency=2, live_trial_limit=2, per_backend_live_trial_limit=2, environment_preparation_limit=2)
        write(Path(j['spec']), spec)
        write(folder/'resumption_round620.json', dict(at=time.time(), unresolved_rows=repaired, valid_rows_preserved=True))


def main():
    prepare()
    deadline = read(D/'protocol.json')['window']['deadline_epoch']
    env = {k:v for k,v in os.environ.items() if k.lower() not in ['http_proxy','https_proxy','all_proxy']}
    env.update(PYTHONPATH=str(R), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', AGENTBAY_LOG_LEVEL='CRITICAL', PYTHONUNBUFFERED='1')
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    attempts, retry = {}, {}
    with (D/'service.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not stopping and time.time()<deadline:
            jobs = read(D/'registration.json')['jobs']
            counts = {j['id']:len(score_rows(j)) for j in jobs}
            evaluate(jobs)
            active = {j['id'] for j in jobs if alive(read(Path(j['folder'])/'supervisor.json').get('supervisor_pid',0))}
            candidates = sorted([j for j in jobs if counts[j['id']]<j['planned'] and j['id'] not in active
                and not (Path(j['folder'])/'stop_experiment_round532.json').exists()
                and not (Path(j['folder'])/'pause_experiment612.json').exists()
                and attempts.get(j['id'],0)<2 and time.time()>=retry.get(j['id'],0)], key=lambda j:(j['priority'], j['id']))
            for j in candidates[:max(0,6-len(active))]:
                try:
                    reopen(j)
                except BlockingIOError:
                    retry[j['id']]=time.time()+300
                    continue
                f = Path(j['folder'])
                with (f/'dispatch.log').open('ab') as log:
                    child = subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'supervisor.json'),
                        '--',str(PY),str(R/'scripts/run_priority_job_round593.py'),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,
                        stdout=log,stderr=log,start_new_session=True)
                attempts[j['id']]=attempts.get(j['id'],0)+1
                retry[j['id']]=time.time()+300
                active.add(j['id'])
                write(D/('launch_'+j['id']+'.json'), dict(at=time.time(),pid=child.pid))
            audit(jobs)
            write(D/'status.json',dict(at=time.time(), deadline_epoch=deadline, manager_pid=os.getpid(), jobs=[dict(j,
                completed=counts[j['id']], running=j['id'] in active, launches=attempts.get(j['id'],0)) for j in jobs]))
            time.sleep(30)
        for j in read(D/'registration.json')['jobs']:
            pid = read(Path(j['folder'])/'supervisor.json').get('supervisor_pid',0)
            if alive(pid):
                os.kill(pid,signal.SIGTERM)
        audit(jobs)
        write(D/'finished.json',dict(at=time.time(),reason='requested_stop' if stopping else 'existing_campaign_deadline'))


if __name__=='__main__':
    main()
