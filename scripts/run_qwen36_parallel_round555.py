"""Run the remaining fixed-policy roster at twelve total concurrent tasks."""
import json,os,signal,subprocess,time
from pathlib import Path

R=Path('/cpfs01/pnx/power_agent')
OLD=R/'artifacts/qwen36_runtime_repair_round554_20261109'
D=R/'artifacts/qwen36_parallel_round555_20261109'
PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp555');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def rows(folder):return read(folder/'manifest.json').get('rows',[])
def combined():
 result={}
 for folder in [OLD/'diagnostic',OLD/'full81',D/'remaining']:
  for row in rows(folder):
   if row.get('valid') and row.get('reward') is not None:result.setdefault(row['task'],row)
 return result
def main():
 env={k:v for k,v in os.environ.items() if k.lower() not in ['http_proxy','https_proxy','all_proxy']}
 env.update(PYTHONPATH=str(R),PYTHONUNBUFFERED='1',AGENTBAY_LOG_LEVEL='CRITICAL',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 child=None;starts=0;retry_at=0;legacy_stopped=False;published=0
 while True:
  if child is not None and child.poll() is not None:child.wait();child=None;retry_at=time.time()+60
  j=read(D/'remaining/job.json');pending=[x for x in j['tasks'] if x not in combined()]
  if pending and child is None and starts<3 and time.time()>=retry_at:
   with (D/'remaining/runner.log').open('ab') as log:
    child=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(D/'remaining/supervisor.json'),'--',str(PY),str(R/'scripts/run_experiment_job_round509.py'),'--job',str(D/'remaining/job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
   starts+=1
  legacy_active=sum(r.get('phase')=='running' for n in ['diagnostic','full81'] for r in rows(OLD/n))
  diag_closed=all(r.get('valid') for r in rows(OLD/'diagnostic'))
  if diag_closed and legacy_active==0 and not legacy_stopped:
   state=read(OLD/'queue_supervisor.json');pid=state.get('supervisor_pid')
   if pid and Path(f'/proc/{pid}/cmdline').exists() and str(OLD/'queue_supervisor.json').encode() in Path(f'/proc/{pid}/cmdline').read_bytes():os.kill(pid,signal.SIGTERM)
   legacy_stopped=True
  vals=combined();score=sum(r['reward'] for r in vals.values())/81
  status=dict(at=time.time(),phase='complete' if len(vals)==81 else 'full_roster_running',concurrency=12,legacy_active=legacy_active,new_active=sum(r.get('phase')=='running' for r in rows(D/'remaining')),completed=len(vals),planned=81,mean=score,full_successes=sum(r['reward']==1 for r in vals.values()),legacy_controller_stopped=legacy_stopped,cohorts=starts)
  write(D/'status.json',status);write(OLD/'parallel_status.json',dict(status_path=str(D/'status.json'),**status))
  if len(vals)>=76 and (published==0 or len(vals)==81 and published<81):
   write(OLD/'paper_promotion.json',dict(at=time.time(),sources=[str(OLD/'diagnostic'),str(OLD/'full81'),str(D/'remaining')],completed=len(vals),planned=81,protocol='Disjoint fixed-policy seed-111 batches; all first-valid outcomes retained'))
   with (D/'paper_refresh.log').open('ab') as log:subprocess.run(['/usr/bin/python',str(R/'scripts/refresh_paper_round552.py')],cwd=R,env=env,stdout=log,stderr=log)
   published=len(vals)
  if len(vals)==81:break
  if child is None and starts>=3:write(D/'status.json',dict(status,phase='needs_attention'));break
  time.sleep(10)
 if child is not None:child.wait()
if __name__=='__main__':main()
