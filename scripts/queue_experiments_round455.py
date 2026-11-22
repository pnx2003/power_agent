"""Fifteen-hour admission window for authorized Qwen/GLM experiments."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT))
from scripts.queue_skills_tuning_round416 import read,write,environment
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.process_admission_round457 import admission_allowed
RUN=ROOT/'artifacts/experiment_window_round455_20261031'
PY=str(ROOT/'artifacts/clawarena_team_env_round305/bin/python')
KEYS='9a2e2d,94825e,f16e72,600b0c,580916,798cc7'


def complete(j):
    f=Path(j['folder']);kind=j['kind']
    if kind=='native_tb':
        d=read(f/'terminal_scores.json');return d.get('valid',0)>=j['planned']
    if kind in ('claw','glm_claw'):
        d=read(f/'terminal.json') or read(f/'status.json')
        return d.get('phase')=='finished' and d.get('completed_units',0)>=j['planned']
    if kind=='skills':
        return len({r['task'] for r in read(f/'manifest.json').get('rows',[]) if r.get('valid')})>=j['planned']
    return False


def launch(j):
    env=environment();env.update(AGENTBAY_KEY_IDS=KEYS,AGENTBAY_KEY_SOFT_CAP='64',TOKIO_WORKER_THREADS='2',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
    env.update(j.get('env',{}));folder=Path(j['folder']);folder.mkdir(parents=True,exist_ok=True)
    command=j.get('command') or [PY,'-u',__file__,'--native-job',j['id']]
    with (folder/'window455.log').open('a') as log:
        return subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)


def native_job(identifier):
    from scripts import run_terminal_research_round335 as runner
    from power_agent import experiment_priority_round376 as priority
    from power_agent.recovery_endpoints_round407 import ready_backends
    reg=read(RUN/'registration.json');spec=next(j for j in reg['jobs'] if j['id']==identifier)
    job=spec['native_job'];folder=Path(spec['folder']);folder.mkdir(parents=True,exist_ok=True)
    if os.environ.get('POWER_RESUME_ROUND457')=='1':
        rows=read(folder/'terminal_manifest.json').get('rows',[])
        scores=read(folder/'terminal_scores.json').get('scores',{})
        job=dict(job,attempt_limit=2,unstarted_attempt_offsets={
            task:sum(r['task']==task for r in rows) for task in job['tasks'] if task not in scores})
    runner.ready_states=lambda:ready_backends(dict(job,endpoint=spec['endpoints'][0],endpoints=spec['endpoints']))
    priority.defer=lambda *a,**k:False
    env=environment();env.update(RESEARCH_BACKGROUND_JOB='1',AGENTBAY_KEY_IDS=KEYS,AGENTBAY_KEY_SOFT_CAP='64')
    with (folder/'window455_native.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=runner.run_job(folder,job,env,{})
    write(folder/'terminal.json',result)


def run():
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=read(RUN/'status.json');active=state.get('active',{}) if state.get('host')==os.uname().nodename else {};starts=state.get('starts',{})
        children={}
        while True:
            reg=read(RUN/'registration.json');now=time.time();rows=[]
            for identifier,child in list(children.items()):
                if child.poll() is not None:children.pop(identifier)
            for identifier,record in list(active.items()):
                if not process_live(record['pid']):active.pop(identifier)
            for j in sorted(reg['jobs'],key=lambda x:(x.get('priority',0),x['id'])):
                done=complete(j);row=dict(id=j['id'],model=j['model'],kind=j['kind'],complete=done,
                    required=j.get('required',True),folder=j['folder']);rows.append(row)
                if done or j['id'] in active or j.get('observe_only') or j.get('paused'):continue
                if not admission_allowed():continue
                if now>=reg['admission_deadline']:continue
                if j.get('not_before') and now<j['not_before']:continue
                if any(not complete(next(k for k in reg['jobs'] if k['id']==dep)) for dep in j.get('dependencies',[])):continue
                if j.get('validation_gate') and not read(Path(j['validation_gate'])).get('passed'):continue
                if j.get('research_gate'):
                    gate=read(Path(j['research_gate']))
                    if gate.get('decision')!='promote':continue
                if not j.get('required',True):
                    if any(not r['complete'] and r['required'] for r in rows if r['model']==j['model']):continue
                    if any(k['model']==j['model'] and k.get('required',True) and not complete(k) for k in reg['jobs']):continue
                    if now+j.get('estimated_hours',3)*3600>reg['admission_deadline']:continue
                if sum(r['model']==j['model'] for r in active.values())>=reg['max_active_groups'].get(j['model'],4):continue
                if starts.get(j['id'],0)>=j.get('max_starts',2):continue
                previous=state.get('last_exit',{}).get(j['id'],0)
                if now-previous<90:continue
                try:child=launch(j)
                except BlockingIOError:continue
                pid=child.pid;children[j['id']]=child
                active[j['id']]=dict(pid=pid,model=j['model'],started=now);starts[j['id']]=starts.get(j['id'],0)+1
            old_active=state.get('active',{})
            for identifier in old_active:
                if identifier not in active:state.setdefault('last_exit',{})[identifier]=now
            state.update(at=now,pid=os.getpid(),host=os.uname().nodename,phase='admitting' if now<reg['admission_deadline'] else 'draining',
                active=active,starts=starts,jobs=rows,admission_deadline=reg['admission_deadline'],
                target_hours=15,physical_caps=reg['physical_caps'])
            write(RUN/'status.json',state)
            if now>=reg['admission_deadline'] and not active:break
            time.sleep(20)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--native-job');args=parser.parse_args()
    if args.native_job:native_job(args.native_job)
    else:run()
