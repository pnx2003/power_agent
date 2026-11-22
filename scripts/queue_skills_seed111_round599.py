"""Complete final-controller ablations on the user's continuing SkillsBench seed."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
R=Path('/cpfs01/pnx/power_agent');P=R/'artifacts/qwen35_evidence_priority_round593_20261114';D=P/'skills_seed111_full599';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
def rows(j):return [r for r in read(Path(j['folder'])/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None]
def main():
 jobs=read(D/'registration.json')['jobs'];children={};prior={};stalls={};delays={}
 env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
 env.update(PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL')
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   for key,p in list(children.items()):
    if p.poll() is not None:
     p.wait();del children[key];j=next(j for j in jobs if j['id']==key);n=len(rows(j));stalls[key]=stalls.get(key,0)+1 if n==prior.get(key,0) else 0;prior[key]=n;delays[key]=time.time()+45
   pool=read(P/'pool/status.json');ready=sum(x.get('ready',False) for x in pool.get('nodes',{}).values());status=[]
   for j in jobs:
    key=j['id'];valid=rows(j);n=len(valid);phase='complete' if n==81 else 'running' if key in children else 'needs_attention' if stalls.get(key,0)>=3 else 'queued'
    if phase=='queued' and ready and len(children)<2 and time.time()>=delays.get(key,0):
     with (Path(j['folder'])/'dispatch.log').open('ab') as log:
      children[key]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(Path(j['folder'])/'supervisor.json'),'--',str(PY),str(R/'scripts/run_priority_job_round593.py'),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
     phase='running'
    status.append(dict(id=key,arm=j['arm'],seed=111,completed=n,planned=81,phase=phase,score=sum(r['reward'] for r in valid)/81 if n==81 else None))
   p=D/'status.json';t=p.with_suffix('.tmp599');t.write_text(json.dumps(dict(at=time.time(),jobs=status,completed=sum(r['completed'] for r in status),planned=162,comparison_seed=111),indent=2));t.replace(p)
   if all(r['phase'] in ('complete','needs_attention') for r in status):break
   time.sleep(20)
if __name__=='__main__':main()
