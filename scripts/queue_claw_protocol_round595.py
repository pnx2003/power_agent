"""Correct the non-audio protocol and retain already valid audio trajectories."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
R=Path('/cpfs01/pnx/power_agent');P=R/'artifacts/qwen35_evidence_priority_round593_20261114';D=P/'claw_protocol595'
PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
def write(p,x):
 t=p.with_suffix('.tmp595');t.write_text(json.dumps(x,indent=2));t.replace(p)
def main():
 from scripts.queue_paper_gaps_round579 import progress
 reg=read(D/'registration.json');jobs=reg['jobs'];children={};counts={};stalls={};delays={}
 env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
 env.update(PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL')
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   for name,p in list(children.items()):
    if p.poll() is not None:
     p.wait();del children[name];j=next(j for j in jobs if j['id']==name);n=progress(j)
     stalls[name]=stalls.get(name,0)+1 if n==counts.get(name,0) else 0;counts[name]=n;delays[name]=time.time()+30
   pool=read(P/'pool/status.json');ready=sum(x.get('ready',False) for x in pool.get('nodes',{}).values());rows=[]
   for j in jobs:
    n=progress(j);name=j['id'];f=Path(j['folder']);phase='complete' if n>=19 else 'running' if name in children else 'needs_attention' if stalls.get(name,0)>=3 else 'queued'
    if phase=='queued' and ready and len(children)<2 and time.time()>=delays.get(name,0):
     with (f/'dispatch.log').open('ab') as log:
      children[name]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'supervisor.json'),'--',str(PY),str(R/'scripts/run_claw_protocol_round595.py'),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
     phase='running'
    rows.append(dict(id=name,parent=j['parent'],completed=n,planned=19,phase=phase))
   # Effective P0 completion counts exclude original non-audio trajectories with the extra specialist.
   non_audio=set(reg['non_audio_tasks']);raw=read(P/'status.json');effective=[]
   lookup={j['parent']:row for j,row in zip(jobs,rows)}
   for j in raw.get('jobs',[]):
    if j['benchmark']!='clawarena_audio':effective.append(j);continue
    report=read(P/'jobs'/j['id']/'report.json');audio=sum(r['scenario_id'] not in non_audio for r in report.get('scenarios',[]))
    corrected=lookup[j['id']];effective.append(dict(j,completed=audio+corrected['completed'],phase='complete' if audio+corrected['completed']==40 else 'correcting_protocol',reused_audio=audio,corrected_non_audio=corrected['completed']))
   p0=[x for x in effective if x['priority']==0]
   write(D/'status.json',dict(at=time.time(),jobs=rows,corrected_non_audio=sum(r['completed'] for r in rows),planned_non_audio=228,effective_p0_completed=sum(r['completed'] for r in p0),effective_p0_planned=sum(r['planned'] for r in p0),effective_jobs=effective,raw_non_audio_results_retained=True))
   if all(r['phase'] in ('complete','needs_attention') for r in rows):break
   time.sleep(20)
if __name__=='__main__':main()
