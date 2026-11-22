"""Fixed, prospective paper experiments, with a twelve-hour admission window."""
import collections
import copy
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

R = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(R))
from scripts import recover_method_round627 as old
from scripts.audit_seed_triplets_round621 import inventory
from scripts.analyze_evidence_round593 import score_rows

D = R/'artifacts/paper_confirmation_round628_20261121'
SEEDS = [3101, 3102, 3103]


def write(p, v):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp628')
    tmp.write_text(json.dumps(v, indent=2)+'\n')
    tmp.replace(p)


def live(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def prepare():
    if (D/'registration.json').exists():
        return
    D.mkdir(parents=True, exist_ok=True)
    groups = inventory()
    templates = {k: old.read(next(iter(groups[k].values()))['fcd']/'job.json')
                 for k in ['automation', 'claw_window3', 'skills', 'tb']}
    templates['claw'] = templates.pop('claw_window3')
    for name, source in [('gateway_source', Path(templates['automation']['source'])),
                         ('terminal_source', old.D/'terminal_source')]:
        shutil.copytree(source, D/name, ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
    write(D/'templates.json', templates)
    # Calibrate randomized episodes on an existing development seed, before the new runs.
    folder = groups['claw_window3'][111]['fcd']
    traces = collections.defaultdict(list)
    for line in (folder/'research_replies.jsonl').open():
        row = json.loads(line)
        plan = row.get('progress_plan') or {}
        if row.get('role') == 'main' and plan.get('observed_new_public_cycle'):
            traces[row.get('scenario')].append(plan['state'])
    episodes = []
    states = []
    for trace in traces.values():
        current = []
        turn = -1
        for state in trace:
            states.append(state)
            if state.get('public_turn', 0) <= turn and current:
                episodes.append(current)
                current = []
            if state.get('active'):
                current.append(state['pressure'])
            elif current:
                episodes.append(current)
                current = []
            turn = state.get('public_turn', 0)
        if current:
            episodes.append(current)
    assert states and episodes
    write(D/'claw_calibration.json', dict(development_seed=111, source=str(folder),
        window=3, public_cycles=len(states), active_fraction=sum(bool(s.get('active')) for s in states)/len(states),
        mean_episode_length=sum(map(len, episodes))/len(episodes), episodes=episodes,
        matching='Expected episode pressure and duration; realized coverage and cost must also be reported.'))
    full_auto = templates['automation']['tasks']
    # Outcome-independent systematic sample: 20 of each domain's 100 registered tasks.
    pilot = [t for domain in ['sales','marketing','operations','support','finance','hr']
             for t in [x for x in full_auto if x.startswith(domain+'.')][::5]]
    assert len(pilot) == 120
    remaining = [t for t in full_auto if t not in pilot]
    jobs = []

    def add(domain, arm, seed, tasks, priority, partition):
        template = templates[domain]
        size = 10 if domain == 'automation' else 1 if domain == 'claw' else 2
        for offset in range(0, len(tasks), size):
            subset = tasks[offset:offset+size]
            name = f'p{priority}_{domain}_{arm}_s{seed}_{partition}_{offset//size:03d}'
            folder = D/'jobs'/name
            def relocate(value):
                if isinstance(value, str): return value.replace(template['folder'], str(folder))
                if isinstance(value, list): return [relocate(v) for v in value]
                if isinstance(value, dict): return {k:relocate(v) for k,v in value.items()}
                return value
            spec = relocate(copy.deepcopy(template))
            for key in ['task_endpoints','task_prerequisites588','unstarted_attempt_offsets',
                        'automation_delegation_round587','historical_reproduction599',
                        'admission_deadline_epoch579','skills_workers_by_phase562',
                        'verifier_mirror615','skills_ablation593','automation_ablation609',
                        'claw_schedule593','selective_feedback615']:
                spec.pop(key, None)
            workers = 2 if domain == 'automation' else 1
            spec.update(id=name, folder=str(folder), tasks=subset, seed=seed,
                seed_tasks=template.get('seed_tasks', template['tasks']), prior_sources=[], reused={},
                source=str(D/'gateway_source'), source_snapshot=str(D/'terminal_source'),
                port=28000+len(jobs), concurrency=workers, live_trial_limit=workers,
                per_backend_live_trial_limit=workers, environment_preparation_limit=workers,
                attempt_limit=2, omni_api_base552='http://127.0.0.1:18912/v1',
                embedding_url='http://127.0.0.1:19851/v1', evidence_arm593=arm,
                priority=priority, runner_script='run_priority_job_round593.py')
            if domain == 'automation':
                if arm == 'matched_static':
                    spec['automation468'].update(errors=False, loops=False, search_streak=0)
                elif arm == 'separate_phases':
                    spec['automation468']['single_call_recovery532'] = False
            elif domain == 'claw':
                if arm == 'matched_static':
                    spec['progress_profile'].update(errors=False, loops=False)
                elif arm == 'random_timing':
                    spec.update(claw_schedule593='random', schedule_calibration593=str(D/'claw_calibration.json'))
            write(folder/'job.json', spec)
            jobs.append(dict(id=name, folder=str(folder), domain=domain, arm=arm,
                             seed=seed, priority=priority, partition=partition,
                             planned=len(subset), workers=workers))

    for seed in SEEDS:
        for arm in ['fcd','matched_static','random_timing']:
            add('claw',arm,seed,templates['claw']['tasks'],0,'full')
        for arm in ['fcd','matched_static','separate_phases']:
            add('automation',arm,seed,pilot,0,'stratified120')
        for arm in ['fcd','matched_static']:
            add('automation',arm,seed,remaining,1,'remaining480')
        for domain in ['tb','skills']:
            add(domain,'fcd',seed,templates[domain]['tasks'],2,'full')
        add('automation','separate_phases',seed,remaining,3,'remaining480')
    # Round-robin within priority across benchmark, arm and seed; long scenarios start early.
    ordered = []
    for priority in range(4):
        buckets = collections.defaultdict(collections.deque)
        for job in jobs:
            if job['priority'] == priority:
                buckets[(job['domain'],job['seed'],job['arm'])].append(job)
        while any(buckets.values()):
            for bucket in buckets.values():
                if bucket:
                    ordered.append(bucket.popleft())
    write(D/'registration.json',dict(seeds=SEEDS,jobs=ordered,pilot_tasks=pilot,
        total_tasks=sum(j['planned'] for j in jobs)))
    write(D/'protocol.json', dict(registered_at=time.time(),seeds=SEEDS,hosts=old.HOSTS,
        duration_hours=12,task_slots_per_host=8,native_server_cap_per_host=12,
        priorities={0:'Claw full 3-seed FCD/static/random timing; Automation stratified120 3-seed FCD/static/separate phases',
                    1:'Complete Automation FCD/static full600 on the same seeds',
                    2:'Independent full-roster FCD confirmation on Terminal and Skills',
                    3:'Complete Automation separate-phase control to full600'},
        no_new_base=True, historical_base=str(old.D/'base_reference.json'),
        static_control='Retain each method clean-state thought/action anchors, turn off all feedback recovery; this differs from standard Base.',
        primary_contrasts=['Claw FCD minus matched static','Claw FCD minus random timing',
                           'Automation FCD minus matched static','Automation coupled minus separate phases'],
        inference='Use all three fixed seeds. Paired task/scenario bootstrap and crossed seed/task sensitivity; scenarios remain clusters and rounds retain micro weights. Historical Base comparisons are descriptive and unpaired.',
        scoring='First valid outcome retained, including zero. Infrastructure retries only. Never select seed triplets or tasks by observed reward. No incomplete cohort called a full-suite score.',
        stopping='At 12h stop admission and terminate this campaign owned workers; retain incomplete artifacts, exclude unfinished outcomes. Leave shared model/audio/asset services running.'))


def run():
    prepare()
    import fcntl
    lock=(D/'manager.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    registration=old.read(D/'registration.json')
    jobs=registration['jobs']
    window=old.read(D/'window.json')
    if not window:
        window=dict(start_epoch=time.time(),deadline_epoch=time.time()+12*3600)
        write(D/'window.json',window)
    env=old.environment()
    env['POWER_NATIVE_ADMISSION_LOG']=str(D/'native_admission.jsonl')
    active={}
    finished={}
    counts={j['id']:0 for j in jobs}
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    while time.time()<window['deadline_epoch'] and not stopping:
        for name,(proc,host,job) in list(active.items()):
            if proc.poll() is not None:
                scores=score_rows(old.read(Path(job['folder'])/'job.json'))
                counts[name]=len(scores)
                finished[name]=dict(exit_code=proc.returncode,completed=len(scores),planned=job['planned'],at=time.time())
                write(Path(job['folder'])/'campaign_outcomes.json',scores)
                del active[name]
        occupied=collections.Counter()
        # Preserve the last running repair; its task slot counts toward the same limit.
        repair_status=old.read(old.D/'status.json')
        for info in repair_status.get('active',{}).values():
            if live(info['supervisor_pid']): occupied[info['host']]+=1
        for proc,host,job in active.values(): occupied[host]+=job['workers']
        pending=[j for j in jobs if j['id'] not in active and j['id'] not in finished]
        for host in old.HOSTS:
            if occupied[host]>=8 or not old.health(host): continue
            while occupied[host]<8:
                job=next((j for j in pending if j['workers']<=8-occupied[host]),None)
                if job is None:break
                pending.remove(job)
                folder=Path(job['folder'])
                spec=old.read(folder/'job.json')
                spec.update(endpoint=host,endpoints=[host],endpoint_caps538={host:12})
                write(folder/'job.json',spec)
                with (folder/'dispatch.log').open('ab') as log:
                    proc=subprocess.Popen([str(old.PY),str(R/'scripts/process_supervisor_round457.py'),
                        '--state',str(folder/'supervisor.json'),'--',str(old.PY),
                        str(R/'scripts/run_priority_job_round593.py'),'--job',str(folder/'job.json')],
                        cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
                active[job['id']]=(proc,host,job)
                occupied[host]+=job['workers']
        for name,(_,_,job) in active.items():
            counts[name]=len(score_rows(old.read(Path(job['folder'])/'job.json')))
        write(D/'status.json',dict(at=time.time(),**window,manager_pid=os.getpid(),
            occupied_slots=dict(occupied),active={n:dict(supervisor_pid=p.pid,host=h,**j) for n,(p,h,j) in active.items()},
            completed_tasks=sum(counts.values()),planned_tasks=registration['total_tasks'],
            queued_jobs=len(pending),finished=finished,
            priority_completed={str(k):sum(counts[j['id']] for j in jobs if j['priority']==k) for k in range(4)}))
        if not active and not pending:break
        time.sleep(20)
    for proc,_,_ in active.values():
        if proc.poll() is None:proc.terminate()
    for proc,_,_ in active.values():
        try:proc.wait(timeout=40)
        except subprocess.TimeoutExpired:proc.kill()
    write(D/'finished.json',dict(at=time.time(),deadline=window['deadline_epoch'],
        reason='deadline_or_signal' if active else 'queue_exhausted',completed_tasks=sum(counts.values()),
        unfinished_jobs=list(active),failed_jobs=[n for n,v in finished.items() if v['completed']<v['planned']]))
    subprocess.run(['/usr/bin/python',str(R/'scripts/analyze_paper_confirmation_round628.py')],cwd=R,env=env)


if __name__=='__main__':
    run() if '--run' in sys.argv else prepare()
