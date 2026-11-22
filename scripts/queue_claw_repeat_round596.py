"""Prioritize the clarified final-controller repeats and summarize paired full runs."""
import fcntl
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
R=Path('/cpfs01/pnx/power_agent');P=R/'artifacts/qwen35_evidence_priority_round593_20261114';D=P/'claw_final_repeat596'
PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
def write(p,x):
 t=p.with_suffix('.tmp596');t.write_text(json.dumps(x,indent=2));t.replace(p)
def main():
 from scripts.queue_paper_gaps_round579 import progress
 from scripts.analyze_evidence_round593 import paired
 reg=read(D/'registration.json');jobs=reg['jobs'];children={};last_counts={};stalls={};delays={};started={}
 env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
 env.update(PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL')
 def values(folder):
  return {r['scenario_id']:(r['rounds_passed'],r['rounds_total']) for r in read(Path(folder)/'report.json').get('scenarios',[])}
 def mean(v):return sum(x[0] for x in v.values())/sum(x[1] for x in v.values())
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   for name,p in list(children.items()):
    if p.poll() is not None:
     p.wait();del children[name];j=next(j for j in jobs if j['id']==name);n=progress(j)
     stalls[name]=stalls.get(name,0)+1 if n==last_counts.get(name,0) else 0;last_counts[name]=n;delays[name]=time.time()+45
   pool=read(P/'pool/status.json');ready=sum(x.get('ready',False) for x in pool.get('nodes',{}).values());rows=[];scores=[]
   counts={j['id']:progress(j) for j in jobs}
   for j in jobs:
    name=j['id'];n=counts[name];folder=Path(j['folder']);phase='complete' if n==40 else 'running' if name in children else 'needs_attention' if stalls.get(name,0)>=3 else 'queued'
    higher_waiting=any(k['priority']<j['priority'] and counts[k['id']]<40 and k['id'] not in children and stalls.get(k['id'],0)<3 for k in jobs)
    if phase=='queued' and ready and not higher_waiting and len(children)<3 and time.time()>=delays.get(name,0):
     with (folder/'dispatch.log').open('ab') as log:
      children[name]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(folder/'supervisor.json'),'--',str(PY),str(R/'scripts/run_priority_job_round593.py'),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
     phase='running';started[name]=started.get(name,0)+1
    if n==40:scores.append(dict(id=name,arm=j['arm'],seed=j['seed'],score=mean(values(folder)),folder=str(folder)))
    rows.append(dict(id=name,arm=j['arm'],seed=j['seed'],priority=j['priority'],completed=n,planned=40,phase=phase,starts=started.get(name,0)))
   static={};static_rows=[]
   for seed,folder in reg['reused_static'].items():
    v=values(folder);n=len(v);static_rows.append(dict(seed=int(seed),completed=n,planned=40,folder=folder,reused=True,score=mean(v) if n==40 else None))
    if n==40:static[int(seed)]=v
   for j in jobs:
    if j['arm']=='matched_static' and counts[j['id']]==40:static[j['seed']]=values(j['folder'])
   fcd={j['seed']:values(j['folder']) for j in jobs if j['arm']=='fcd' and counts[j['id']]==40}
   fresh_fcd={s:v for s,v in fcd.items() if s!=111};fresh_static={s:v for s,v in static.items() if s!=111}
   paired_fresh=paired(fresh_fcd,fresh_static)
   stats={}
   for arm,streams in [('fcd',fresh_fcd),('matched_static',fresh_static)]:
    scores_by_seed={s:mean(v) for s,v in streams.items()};vals=list(scores_by_seed.values())
    stats[arm]=dict(seeds=sorted(streams),scores=scores_by_seed,mean=statistics.mean(vals) if vals else None,std=statistics.stdev(vals) if len(vals)>1 else None)
   write(D/'status.json',dict(at=time.time(),ready_machines=ready,completed=sum(r['completed'] for r in rows),planned=480,jobs=rows,reused_static=static_rows,completed_scores=scores,
    fresh_seed_statistics=stats,fresh_seed_paired_comparison=paired_fresh,seed111_reproduction=[x for x in scores if x['seed']==111],
    target=reg['target'],notes='Only completed full40 trajectories enter scores. Historical development seed111 and its repetition are separate from fresh-seed averages.'))
   if all(r['phase'] in ('complete','needs_attention') for r in rows):break
   time.sleep(20)
if __name__=='__main__':main()
