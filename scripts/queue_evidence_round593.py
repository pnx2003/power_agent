"""Priority evidence queue; independent subreapers reap all owned workers."""
import fcntl
import errno
import json
import os
from pathlib import Path
import signal
import subprocess
import time
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen35_evidence_priority_round593_20261114'
PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):
 for attempt in range(3):
  try:return json.loads(p.read_text())
  except (FileNotFoundError,json.JSONDecodeError):return {}
  except OSError as error:
   # The shared filesystem has returned ESTALE during live status reads.
   # Reopen the path; do not treat an unreadable live supervisor as absent.
   if error.errno!=errno.ESTALE or attempt==2:raise
   time.sleep(.05*(attempt+1))
def write(p,v):
 t=p.with_suffix('.tmp593');t.write_text(json.dumps(v,indent=2));t.replace(p)
def alive(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
 except (OSError,ValueError):return False

def main():
 from scripts.assess_automation_tuning_round493 import outcomes
 from scripts.queue_paper_gaps_round579 import progress
 jobs=read(D/'registration.json')['jobs']
 def count(j):
  return len(outcomes(Path(j['folder']))) if j['benchmark']=='automationbench' else progress(j)
 env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
 env.update(PYTHONPATH=str(R)+':/cpfs01/pnx/terminal-bench-2-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL',LITELLM_LOCAL_MODEL_COST_MAP='True')
 children={};last_counts={};stalls={};retry_after={};starts={};last_advance={}
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   for name,p in list(children.items()):
    if p.poll() is not None:
     p.wait();del children[name]
     j=next(j for j in jobs if j['id']==name);n=count(j)
     stalls[name]=stalls.get(name,0)+1 if n==last_counts.get(name,0) else 0
     last_counts[name]=n;retry_after[name]=time.time()+45
   pool=read(D/'pool/status.json')
   fresh=time.time()-pool.get('at',0)<90
   ready=sum(bool(x.get('ready')) for x in pool.get('nodes',{}).values()) if fresh else 0
   counts={j['id']:count(j) for j in jobs}
   # Raise concurrent jobs to hide VM preparation/tool latency; the pool alone caps native work.
   max_jobs=max(2,ready+3) if ready else 0
   rows=[]
   minimum=min((j['priority'] for j in jobs if counts[j['id']]<j['planned'] and stalls.get(j['id'],0)<3),default=None)
   external={j['id'] for j in jobs if j['id'] not in children and alive(read(Path(j['folder'])/'supervisor.json').get('supervisor_pid',0))}
   for j in jobs:
    name=j['id'];n=counts[name];f=Path(j['folder']);running=name in children or name in external
    phase='complete' if n>=j['planned'] else 'running' if running else 'needs_attention' if stalls.get(name,0)>=3 else 'queued'
    # Fill unused admission slots from the next tier only when the current tier is all admitted.
    pending_high=any(k['priority']<j['priority'] and counts[k['id']]<k['planned'] and k['id'] not in children and k['id'] not in external and stalls.get(k['id'],0)<3 for k in jobs)
    if phase=='queued' and ready and not pending_high and len(children)+len(external)<max_jobs and time.time()>=retry_after.get(name,0):
     with (f/'dispatch.log').open('ab') as log:
      children[name]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'supervisor.json'),'--',str(PY),str(R/'scripts/run_priority_job_round593.py'),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
     starts[name]=starts.get(name,0)+1;phase='running';last_advance[name]=(time.time(),n)
    if phase=='running':
     at,previous=last_advance.get(name,(time.time(),n))
     if n!=previous:last_advance[name]=(time.time(),n)
     elif time.time()-at>10800 and name in children:
      # A stalled coordinator is restarted only after its subreaper has cleaned workers.
      children[name].send_signal(signal.SIGTERM);last_advance[name]=(time.time(),n)
    rows.append(dict(id=name,benchmark=j['benchmark'],completed=n,planned=j['planned'],priority=j['priority'],phase=phase,starts=starts.get(name,0),empty_exit_count=stalls.get(name,0)))
   write(D/'status.json',dict(at=time.time(),ready_machines=ready,maximum_physical_requests=ready*12,active_native_requests=sum(x.get('active',0) for x in pool.get('nodes',{}).values()),running_jobs=sum(x['phase']=='running' for x in rows),jobs=rows,completed=sum(x['completed'] for x in rows),planned=sum(x['planned'] for x in rows)))
   if all(x['phase'] in ('complete','needs_attention') for x in rows):break
   time.sleep(20)
if __name__=='__main__':main()
