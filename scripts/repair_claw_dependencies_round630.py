"""Independently rerun only Claw executions with recorded missing-rg failures."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time

R=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(R))
from scripts.independent_resume_round629 import PY,NODES,read,write,launch,alive,healthy
from scripts.analyze_evidence_round593 import score_rows

AUDIT=R/'artifacts/claw_execution_audit_round630_20261122'
D=AUDIT/'dependency_repair'
OLD=R/'artifacts/paper_confirmation_round628_20261121'


def prepare():
    if (D/'registration.json').exists():
        return
    faults=read(AUDIT/'missing_dependency_jobs.json')
    affected={j['job'] for jobs in faults['affected'].values() for j in jobs}
    queues={n:[] for n in NODES}
    jobs=[]
    for original in read(OLD/'registration.json')['jobs']:
        if original['id'] not in affected:
            continue
        old_folder=Path(original['folder'])
        folder=D/'jobs'/('repair630_'+original['id'])
        spec=read(old_folder/'job.json')
        def relocate(v):
            if isinstance(v,str):return v.replace(str(old_folder),str(folder))
            if isinstance(v,list):return [relocate(x) for x in v]
            if isinstance(v,dict):return {k:relocate(x) for k,x in v.items()}
            return v
        spec=relocate(copy.deepcopy(spec))
        node=NODES[len(jobs)%len(NODES)]
        endpoint='http://127.0.0.1:'+('18610' if node=='local' else '18600')
        spec.update(id=folder.name,folder=str(folder),port=36000+len(jobs),
            endpoint=endpoint,endpoints=[endpoint],endpoint_caps538={endpoint:12},
            concurrency=1,live_trial_limit=1,per_backend_live_trial_limit=1,
            environment_preparation_limit=1,prior_sources=[],reused={},
            infrastructure_repair630=dict(original_job=original['id'],reason='Recorded Grep failure: ripgrep was not installed.'))
        write(folder/'job.json',spec)
        job=dict(id=spec['id'],original_id=original['id'],original_folder=str(old_folder),
            folder=str(folder),node=node,domain='claw',arm=original['arm'],
            seed=original['seed'],tasks=spec['tasks'],planned=1)
        jobs.append(job)
        queues[node].append(job)
    for node in NODES:
        original_window=read(R/'artifacts/independent_resume_round629_20261122/nodes'/node/'window.json')
        write(D/'nodes'/node/'queue.json',dict(node=node,jobs=queues[node],deadline_epoch=original_window['deadline_epoch']))
    write(D/'registration.json',dict(at=time.time(),jobs=jobs,
        selection='All and only original Claw jobs whose manager transcript contains the missing-ripgrep runtime error. Selection does not use reward.',
        method='Original FCD/static/random policy, profile, fixed seed, task roster, worker pool and task budgets unchanged. Precision variant is not used.',
        reporting='Keep original outcomes. Retain the first complete repaired result, including zero; report all selected reruns and merged original cohorts separately.',
        deployment='One additional Claw scenario per host; six independent detached queues; stop at the original continuation deadline.'))


def run(node):
    folder=D/'nodes'/node
    lock=(folder/'manager.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    queue=read(folder/'queue.json')
    jobs=queue['jobs']
    history=read(folder/'history.json')
    active={}
    children={}
    for j in jobs:
        state=read(Path(j['folder'])/'supervisor.json')
        if alive(state) and state.get('exit_code') is None:
            active[j['id']]=dict(j,supervisor_pid=state['supervisor_pid'])
    stopping=False
    last_completed=-1
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    while not stopping and time.time()<queue['deadline_epoch']:
        counts={j['id']:len(score_rows(read(Path(j['folder'])/'job.json'))) for j in jobs}
        for name,j in list(active.items()):
            proc=children.get(name)
            state=read(Path(j['folder'])/'supervisor.json')
            running=proc.poll() is None if proc is not None else alive(state) and state.get('exit_code') is None
            if not running:
                if proc is not None:proc.wait()
                history.setdefault(name,{}).update(last_exit=time.time())
                del active[name]
        pending=[j for j in jobs if not counts[j['id']] and j['id'] not in active and history.get(j['id'],{}).get('starts',0)<2]
        if not active and pending:
            job=pending[0]
            spec=read(Path(job['folder'])/'job.json')
            if healthy(spec['endpoint']+'/health') and healthy('http://127.0.0.1:18912/health'):
                jf=Path(job['folder'])
                proc=launch(node,jf/'supervisor.json',
                    [PY,R/'scripts/run_priority_job_round593.py','--job',jf/'job.json'],jf/'dispatch.log')
                children[job['id']]=proc
                active[job['id']]=dict(job,supervisor_pid=proc.pid)
                previous=history.get(job['id'],{})
                history[job['id']]=dict(starts=previous.get('starts',0)+1,at=time.time())
                write(folder/'history.json',history)
        write(folder/'status.json',dict(at=time.time(),node=node,host=socket.gethostname(),
            manager_pid=os.getpid(),deadline_epoch=queue['deadline_epoch'],active=active,
            completed=sum(counts.values()),planned=len(jobs),
            jobs=[dict(id=j['id'],completed=counts[j['id']],running=j['id'] in active,
                starts=history.get(j['id'],{}).get('starts',0)) for j in jobs]))
        if sum(counts.values())!=last_completed:
            from scripts.report_claw_audit_round630 import report
            report()
            last_completed=sum(counts.values())
        if not active and not pending:
            break
        time.sleep(20)
    for j in active.values():
        state=read(Path(j['folder'])/'supervisor.json')
        if alive(state):os.kill(state['supervisor_pid'],signal.SIGTERM)
    write(folder/'finished.json',dict(at=time.time(),stopping=stopping))


def start(node):
    folder=D/'nodes'/node
    state=read(folder/'manager_supervisor.json')
    if alive(state) and state.get('exit_code') is None:
        print(json.dumps(dict(node=node,already_running=state['supervisor_pid'])))
        return
    proc=launch(node,folder/'manager_supervisor.json',
        [PY,R/'scripts/repair_claw_dependencies_round630.py','--node',node],folder/'manager.log')
    print(json.dumps(dict(node=node,host=socket.gethostname(),supervisor_pid=proc.pid)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--launch',choices=NODES)
    parser.add_argument('--node',choices=NODES)
    args=parser.parse_args()
    if args.prepare:prepare()
    elif args.launch:start(args.launch)
    else:run(args.node)
