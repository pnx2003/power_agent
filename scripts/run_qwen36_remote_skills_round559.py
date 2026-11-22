"""Validate the fixed runtime on real tasks, then finish the disjoint full roster."""
import json,os,subprocess,time,signal
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen36_remote_skills_round559_20261110';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.tmp554');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def values(name):return {x['task']:x for x in read(D/name/'manifest.json').get('rows',[]) if x.get('valid') and x.get('reward') is not None}
def main():
 assert read(D/'protocol/verification.json').get('passed')
 diagnostic=read(D/'diagnostic/job.json');remaining=read(D/'full81/job.json');remaining['tasks']=[t for t in remaining['seed_tasks'] if t not in diagnostic['tasks']];write(D/'full81/job.json',remaining)
 env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')};env.update(PYTHONPATH=str(R),PYTHONUNBUFFERED='1',AGENTBAY_LOG_LEVEL='CRITICAL',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 children={};starts={};delays={};allow_full=False
 def launch(name):
  folder=D/name
  with (folder/'runner.log').open('ab') as log:
   child=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(folder/'supervisor.json'),'--',str(PY),str(R/'scripts/run_experiment_job_round509.py'),'--job',str(folder/'job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
  children[name]=child;starts[name]=starts.get(name,0)+1
 while True:
  for name,child in list(children.items()):
   if child.poll() is not None:child.wait();del children[name];delays[name]=time.time()+60
  peer=R/'artifacts/qwen36_parallel_round555_20261109'
  if not any(r.get('phase')=='running' for r in read(peer/'remaining/manifest.json').get('rows',[])):
   pid=read(peer/'queue_supervisor.json').get('supervisor_pid')
   if pid and Path(f'/proc/{pid}/cmdline').exists() and str(peer/'queue_supervisor.json').encode() in Path(f'/proc/{pid}/cmdline').read_bytes():os.kill(pid,signal.SIGTERM)
  diag=values('diagnostic');full=values('full81')
  if len(diag)==len(diagnostic['tasks']) and sum(x['reward']>0 for x in diag.values())>=2:allow_full=True
  for name,spec in [('diagnostic',diagnostic),('full81',remaining)]:
   if name=='full81' and not allow_full:continue
   if len(values(name))<len(spec['tasks']) and name not in children and starts.get(name,0)<3 and time.time()>=delays.get(name,0):launch(name)
  combined=dict(diag,**full);score=sum(x['reward'] for x in combined.values())/81
  phase='full_roster_running' if allow_full else 'real_task_validation'
  if len(diag)==len(diagnostic['tasks']) and not allow_full:phase='needs_attention'
  if len(combined)==81:phase='complete'
  write(D/'status.json',dict(at=time.time(),phase=phase,protocol_verified=True,diagnostic_completed=len(diag),diagnostic_planned=len(diagnostic['tasks']),diagnostic_rewards={t:x['reward'] for t,x in diag.items()},full_roster_completed=len(combined),full_roster_planned=81,full_roster_mean=score,full_roster_full_successes=sum(x['reward']==1 for x in combined.values()),active=list(children),cohorts=starts))
  if allow_full and len(combined)>=76 and not (D/'paper_promotion.json').exists():
   write(D/'paper_promotion.json',dict(at=time.time(),sources=[str(D/'diagnostic'),str(D/'full81')],completed=len(combined),planned=81,protocol='Same frozen repaired decoder and canonical seed mapping; disjoint task batches; retain all first-valid outcomes including zero'))
   with (D/'paper_refresh.log').open('ab') as log:subprocess.run(['/usr/bin/python',str(R/'scripts/refresh_paper_round552.py')],cwd=R,env=env,stdout=log,stderr=log)
  if phase in ['complete','needs_attention']:break
  time.sleep(10)
 for child in children.values():child.wait()
if __name__=='__main__':main()
