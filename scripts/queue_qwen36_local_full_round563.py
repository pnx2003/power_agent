"""Finish the fixed local seed-112 pair, preserving previous diagnostics."""
import json,os,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen36_skills_phase_round560_20261110';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp563');q.write_text(json.dumps(x,indent=2));q.replace(p)
def valid(folder):return {r['task']:r for r in read(folder/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None}
def main():
 env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')};env.update(PYTHONPATH=str(R),PYTHONUNBUFFERED='1',AGENTBAY_LOG_LEVEL='CRITICAL',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 children={};starts={};folders={};sources={}
 for i,arm in enumerate(['mild_fcd','mild_static']):
  legacy=D/('local_'+arm)/'diagnostic';extra=D/('local_extra_'+arm)/'validation';j=read(legacy/'job.json');excluded=set(j['tasks']+read(extra/'job.json')['tasks']);f=D/('local_full_'+arm)/'remaining';sources[arm]=[legacy,extra,f];folders[arm]=f
  reserved=[D/('local_'+name)/'diagnostic/manifest.json' for name in (["general_fcd","mild_fcd"] if arm=='mild_fcd' else ["general_static","mild_static"])]
  j.update(id=f'qwen36_local_full_{arm}_s112',folder=str(f),tasks=[t for t in j['seed_tasks'] if t not in excluded],port=39590+i,concurrency=6,environment_preparation_limit=3,skills_retry_script=str(R/'scripts/run_skillsbench_retry_round556.py'),parallel_active_manifests556=list(map(str,reserved)),endpoint_caps538={j['endpoints'][0]:12});write(f/'job.json',j)
 write(D/'local_full_plan.json',dict(seed=112,canonical_tasks=81,sources={k:list(map(str,v)) for k,v in sources.items()},additional_tasks_per_arm=75,policy='Same fixed samplers, seed mapping and official budgets. Preserve all previous valid zeros. Admit six workers per arm minus the two corresponding legacy workers until they finish; twelve total evaluation workers on this machine.'))
 def launch(arm):
  f=folders[arm]
  with (f/'runner.log').open('ab') as log:
   children[arm]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'supervisor.json'),'--',str(PY),str(R/'scripts/run_experiment_job_round509.py'),'--job',str(f/'job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
  starts[arm]=starts.get(arm,0)+1
 for arm in folders:launch(arm)
 while True:
  for arm,c in list(children.items()):
   if c.poll() is not None:c.wait();del children[arm]
  results={}
  for arm,f in folders.items():
   combined={}
   for source in sources[arm]:combined.update(valid(source))
   results[arm]=dict(completed=len(combined),planned=81,passed=sum(r['reward']==1 for r in combined.values()),reward_sum=sum(r['reward'] for r in combined.values()))
   if len(valid(f))<75 and arm not in children and starts[arm]<2:launch(arm)
  phase='complete' if all(x['completed']==81 for x in results.values()) else 'running' if children else 'needs_attention'
  write(D/'local_full_status.json',dict(at=time.time(),phase=phase,active=list(children),results=results))
  if phase!='running':break
  time.sleep(20)
 for c in children.values():c.wait()
if __name__=='__main__':main()
