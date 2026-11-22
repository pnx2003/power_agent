"""Distributed admission of frozen Skills candidates and matched controls."""
import argparse
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.queue_skills_tuning_round416 import read,write,environment
from scripts.process_admission_round457 import admission_allowed
from scripts.report_skills_mainline_scale_round461 import task_scores
RUN=ROOT/'artifacts/skills_mainline_scale_round461_20261101';PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
def main():
    p=argparse.ArgumentParser();p.add_argument('--node',required=True);args=p.parse_args();directory=RUN/'nodes'/args.node;directory.mkdir(parents=True,exist_ok=True)
    with (directory/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reg=read(RUN/'registration.json');jobs=[j for j in reg['jobs'] if j['node']==args.node];children={};starts={};exits={};env=environment()
        env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKIO_WORKER_THREADS='1',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',POWER_MAX_HOST_THREADS='6000')
        while True:
            for name,(child,j) in list(children.items()):
                if child.poll() is not None:exits[name]=dict(code=child.returncode,at=time.time());del children[name]
            gates=read(RUN/'gates.json');selection=read(RUN/'selection.json');unit=read(RUN/'unit_validation.json').get('passed')
            def admitted(j):
                if j['phase']=='pilot':
                    return j['role']!='matched_ablation' or j['owner'] in selection.get(j['tag'],{}).get('selected',[])
                prior='pilot' if j['phase']=='confirmation' else 'confirmation'
                return any(g['tag']==j['tag'] and g['phase']==prior and g['passed'] and
                    (j['role']=='common' or g['policy']==(j.get('owner') or j['policy'])) for g in gates.values())
            def priority(j):
                return (j['phase']!='pilot',0 if j['role']=='common' and j['policy'].startswith('skills_static_') and j['policy'].endswith('461') else 1 if j['role']=='candidate' else 2,j['id'])
            for j in sorted(jobs,key=priority):
                name=j['id']
                if name in children or len(task_scores(j['folder']))>=j['planned'] or starts.get(name,0)>=2:continue
                if not unit or time.time()>reg['admission_deadline'] or not admission_allowed() or not admitted(j):continue
                if name in exits and time.time()-exits[name]['at']<180:continue
                if sum(s['tag']==j['tag'] for _,s in children.values())>=(2 if j['tag']=='qwen35' else 1):continue
                folder=Path(j['folder']);folder.mkdir(parents=True,exist_ok=True)
                with (folder/'coordinator.lock').open('a') as check:
                    try:fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                with (directory/(name+'.log')).open('a') as log:
                    child=subprocess.Popen([str(PY),'-u',str(ROOT/'scripts/run_skills_mainline_scale_round461.py'),'--job',j['spec']],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
                children[name]=(child,j);starts[name]=starts.get(name,0)+1
            write(directory/'status.json',dict(at=time.time(),host=socket.gethostname(),pid=os.getpid(),active={n:p.pid for n,(p,_) in children.items()},starts=starts,exits=exits,physical_lane_cap=6,admission_deadline=reg['admission_deadline']))
            if time.time()>reg['admission_deadline'] and not children:break
            time.sleep(20)
if __name__=='__main__':main()
