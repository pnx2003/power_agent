"""Run OOM repairs first, fill missing ablations/baselines, and reuse valid data."""
import fcntl,json,os,subprocess,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');RUN=ROOT/'artifacts/experiment_completion_round480_20261101'
from scripts.queue_skills_tuning_round416 import read,write,environment
PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
def main():
 reg=read(RUN/'registration.json');jobs=reg['jobs'];children={};attempts={};errors={}
 with (RUN/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   for name,(p,j) in list(children.items()):
    if p.poll() is not None:
     if p.returncode:errors[name]=dict(at=time.time(),code=p.returncode,log=str(RUN/(name+'.log')))
     del children[name]
   for job in sorted(jobs,key=lambda j:(j['priority'],j['benchmark']!='clawarena_audio',j['port'])):
    name=job['id'];folder=Path(job['folder']);state=read(folder/'status.json')
    if not job['tasks']:
     if state.get('phase')!='reused_complete':write(folder/'status.json',dict(phase='reused_complete',reused=len(job['reused'])))
     continue
    if name in children or state.get('phase') in ['finished','reused_complete'] or attempts.get(name,0)>=1:continue
    kind=job['benchmark'];limit=3 if kind=='clawarena_audio' else 8
    if sum(j['benchmark']==kind for _,j in children.values())>=limit:continue
    with (RUN/(name+'.log')).open('a') as log:
     p=subprocess.Popen([str(PY),'-u',str(ROOT/'scripts/run_completion_job_round480.py'),'--job',str(folder/'job.json')],cwd=ROOT,env=environment(),stdin=subprocess.DEVNULL,stdout=log,stderr=log)
    children[name]=(p,job);attempts[name]=attempts.get(name,0)+1
   write(RUN/'status.json',dict(at=time.time(),host=os.uname().nodename,phase='running' if children else 'finished_or_needs_attention',active={n:dict(pid=p.pid,benchmark=j['benchmark'],model=j['tag']) for n,(p,j) in children.items()},attempts=attempts,errors=errors,all_old_results_preserved=True))
   if not children:break
   time.sleep(10)
if __name__=='__main__':main()
