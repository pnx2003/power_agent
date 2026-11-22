"""Spend the Automation allocation on the user's selected frozen candidate."""
import fcntl,json,socket,time
from pathlib import Path
from scripts.queue_skills_tuning_round416 import read,write
from scripts.search_automationbench_round468 import scores,compare,launch,BASE
ROOT=Path('/cpfs01/pnx/power_agent')
RUN=ROOT/'artifacts/automationbench_full_candidate_round470_20261101'
OLD=ROOT/'artifacts/automationbench_search_round468_20261101'
NAME='auto_typed_balanced_p2468'

def collected():
 prior=read(OLD/'registration.json');all_scores={}
 for j in prior['jobs']:
  if j['name']==NAME:all_scores.update(scores(j))
 for j in read(RUN/'registration.json')['jobs']:
  for task,value in scores(j).items():all_scores.setdefault(task,value)
 return all_scores

def report():
 reg=read(RUN/'registration.json');s=collected();base={t['name']:t for t in read(BASE)['tasks']}
 result=dict(at=time.time(),candidate=NAME,completed=len(s),planned=600,passed=sum(v['passed'] for v in s.values()),mean_reward=sum(v['score'] for v in s.values())/len(s) if s else None,paired_base=compare(s,base,reg['canonical_tasks']),complete=len(s)==600,interpretation='Exploratory full-benchmark evaluation following user selection; no independent confirmation claim.')
 write(RUN/'summary.json',result)
 write(RUN/'selected_results.json',dict(result,tasks=[dict(name=t,**s[t]) for t in reg['canonical_tasks'] if t in s]))
 return s

def main():
 reg=read(RUN/'registration.json');active={};attempts={};errors={}
 with (RUN/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   for name,(g,c,j) in list(active.items()):
    if c.poll() is not None:
     g.terminate();g.wait(timeout=30)
     if c.returncode:errors[name]=dict(code=c.returncode,at=time.time())
     del active[name]
   s=report()
   for j in reg['jobs']:
    if j['id'] in active or attempts.get(j['id'],0)>=3:continue
    pending=[t for t in j['tasks'] if t not in s]
    if not pending or time.time()>reg['admission_deadline']:continue
    attempts[j['id']]=attempts.get(j['id'],0)+1
    try:
     g,c=launch(j,pending,attempts[j['id']]);active[j['id']]=(g,c,j)
    except Exception as exc:errors[j['id']]=dict(error=str(exc),at=time.time())
   write(RUN/'status.json',dict(at=time.time(),host=socket.gethostname(),active={n:dict(gateway=g.pid,evaluation=c.pid) for n,(g,c,_) in active.items()},attempts=attempts,errors=errors,physical_cap=96,per_host_cap=12,selected_candidate=NAME,skills_tasks_untouched=True))
   if not active:break
   time.sleep(15)
if __name__=='__main__':main()
