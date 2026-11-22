"""Run additional registered Qwen3.5 candidates using released warm VMs only."""
import fcntl,subprocess,time
from pathlib import Path
from scripts.queue_skills_tuning_round416 import read,write,environment
from scripts.report_skills_mainline_scale_round461 import task_scores
ROOT=Path('/cpfs01/pnx/power_agent');RUN=ROOT/'artifacts/skills_throughput_repair_round475_20261101';PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
def main():
 jobs=read(RUN/'registration.json')['jobs'];children={};attempts={}
 with (RUN/'extra_queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   for name,(c,j) in list(children.items()):
    if c.poll() is not None:del children[name]
   for j in jobs:
    if j['id'] in children or len(task_scores(j['folder']))>=j['planned'] or attempts.get(j['id'],0)>=2:continue
    folder=Path(j['folder']);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'coordinator.lock').open('a') as check:
     try:fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:continue
    with (RUN/(j['id']+'.log')).open('a') as log:
     c=subprocess.Popen([str(PY),'-u',str(ROOT/'scripts/run_skills_mainline_scale_round461.py'),'--job',j['spec']],cwd=ROOT,env=environment(),stdin=subprocess.DEVNULL,stdout=log,stderr=log)
    children[j['id']]=(c,j);attempts[j['id']]=attempts.get(j['id'],0)+1
   write(RUN/'extra_status.json',dict(at=time.time(),active={k:v[0].pid for k,v in children.items()},attempts=attempts,warm_only=True))
   if not children:break
   time.sleep(10)
if __name__=='__main__':main()
