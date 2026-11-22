"""Drain cancelled static trials and reuse their warm VMs for registered parameters."""
import asyncio,fcntl,json,os,signal,subprocess,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent')
from scripts.queue_skills_tuning_round416 import read,write,environment
from power_agent.skills_vm_pool_round376 import offer
RUN=ROOT/'artifacts/skills_parameter_reuse_round469_20261101'
PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python'

def main():
 selected=read(RUN/'registration.json')['jobs'];children={};attempts={};offered=set();stopped=set()
 cancelled=[('skills_static_replay_round462_20261101','dlc1aqvb4b9z28mh'),('skills_static_full_round463_20261101','dlc1xhse8bby3ur5')]
 with (RUN/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   draining=[]
   for name,remote in cancelled:
    run=ROOT/'artifacts'/name;jobs=read(run/'registration.json')['jobs'];busy=False
    for j in jobs:
     if j['seed']!=333:continue
     state=read(Path(j['folder'])/'retry_controller_round315.json')
     for w in state.get('workers',{}).values():
      sid=w.get('session_id')
      if w.get('phase') in ['finished','drained_duplicate'] and sid:
       if sid not in offered:offer(sid,j['folder'],once=True);offered.add(sid)
      elif w.get('phase') not in ['failed','deferred_primary_priority','drained_duplicate']:
       busy=True;draining.append(dict(job=j['id'],phase=w.get('phase')))
    if not busy and name not in stopped:
     from scripts.dlc_terminal_exec_round134 import run_python
     source="import os,signal,json\nfrom pathlib import Path\np=Path("+repr(str(run/'supervisor_status.json'))+")\nd=json.loads(p.read_text());pid=d['supervisor_pid']\nassert 'process_supervisor_round457.py' in Path(f'/proc/{pid}/cmdline').read_text()\nos.kill(pid,signal.SIGTERM)\nprint('static supervisor stopped',pid)"
     try:asyncio.run(run_python(remote,source));stopped.add(name)
     except Exception as exc:write(RUN/'drain_error.json',dict(at=time.time(),run=name,error=str(exc)[:350]))
   for name,(child,j) in list(children.items()):
    if child.poll() is not None:del children[name]
   for j in selected:
    if j['id'] in children or attempts.get(j['id'],0)>=2:continue
    from scripts.report_skills_mainline_scale_round461 import task_scores
    if len(task_scores(j['folder']))>=j['planned']:continue
    folder=Path(j['folder']);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'coordinator.lock').open('a') as check:
     try:fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:continue
    with (RUN/(j['id']+'.log')).open('a') as log:
     child=subprocess.Popen([str(PY),'-u',str(ROOT/'scripts/run_skills_mainline_scale_round461.py'),'--job',j['spec']],cwd=ROOT,env=environment(),stdin=subprocess.DEVNULL,stdout=log,stderr=log)
    children[j['id']]=(child,j);attempts[j['id']]=attempts.get(j['id'],0)+1
   write(RUN/'status.json',dict(at=time.time(),offered_warm_vms=len(offered),static_workers_draining=len(draining),static_queues_stopped=sorted(stopped),active={k:v[0].pid for k,v in children.items()},attempts=attempts,parameter_jobs=len(selected),new_vm_allocation=False))
   if len(stopped)==2 and not children:break
   time.sleep(10)
if __name__=='__main__':main()
