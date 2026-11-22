"""Finish disjoint queued tasks using the fast shared model service."""
import json,os,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen36_skills_phase_round560_20261110';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp564');q.write_text(json.dumps(x,indent=2));q.replace(p)
def valid(f):return {r['task']:r for r in read(f/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None}
def main():
 plan=read(D/'fast_pool_plan.json');children={};starts={};env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')};env.update(PYTHONPATH=str(R),PYTHONUNBUFFERED='1',AGENTBAY_LOG_LEVEL='CRITICAL',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 def launch(arm):
  f=Path(plan['arms'][arm]['folder'])
  with (f/'runner.log').open('ab') as log:
   children[arm]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'supervisor.json'),'--',str(PY),str(R/'scripts/run_experiment_job_round509.py'),'--job',str(f/'job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
  starts[arm]=starts.get(arm,0)+1
 for arm in plan['arms']:launch(arm)
 while True:
  for arm,c in list(children.items()):
   if c.poll() is not None:c.wait();del children[arm]
  results={}
  for arm,spec in plan['arms'].items():
   f=Path(spec['folder']);combined={}
   for source in spec['sources']:combined.update(valid(Path(source)))
   results[arm]=dict(completed=len(combined),planned=81,passed=sum(r['reward']==1 for r in combined.values()),reward_sum=sum(r['reward'] for r in combined.values()),fast_remaining_completed=len(valid(f)),fast_remaining_planned=spec['tasks'])
   if len(valid(f))<spec['tasks'] and arm not in children and starts[arm]<2:launch(arm)
  phase='complete' if all(x['completed']==81 for x in results.values()) else 'running' if children else 'awaiting_original_trials'
  write(D/'fast_pool_status.json',dict(at=time.time(),phase=phase,active=list(children),results=results))
  if phase=='complete':break
  if phase=='awaiting_original_trials' and all(len(valid(Path(s['folder'])))==s['tasks'] for s in plan['arms'].values()):time.sleep(30);continue
  if not children:break
  time.sleep(20)
 for c in children.values():c.wait()
if __name__=='__main__':main()
