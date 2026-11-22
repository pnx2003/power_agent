"""Add four independent validation workers per endpoint without interrupting trials."""
import json,os,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen36_skills_phase_round560_20261110';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp562');q.write_text(json.dumps(x,indent=2));q.replace(p)
def main():
 env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')};env.update(PYTHONPATH=str(R),PYTHONUNBUFFERED='1',AGENTBAY_LOG_LEVEL='CRITICAL',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 tasks=['jax-computing-basics','manufacturing-codebook-normalization','weighted-gdp-calc'];arms=['general_fcd','general_static','mild_fcd','mild_static'];jobs={};children={};starts={}
 for host,endpoint in [('remote','http://109.22.128.141:8000'),('local','http://109.22.117.207:18610')]:
  for i,arm in enumerate(arms):
   name=f'{host}_extra_{arm}';f=D/name/'validation';j=read(D/arm/'pilot/job.json');j.update(id=f'qwen36_{name}_s112',seed=112,tasks=tasks,folder=str(f),endpoint=endpoint,endpoints=[endpoint],port=39580+i+(4 if host=='local' else 0),slot_directory=str(D/('request_slots' if host=='remote' else 'local_request_slots')),endpoint_caps538={endpoint:12},concurrency=1,environment_preparation_limit=1)
   if host=='remote':j['slot_directory']=str(R/'artifacts/qwen36_remote_skills_round559_20261110/request_slots')
   write(f/'job.json',j);jobs[name]=f
 write(D/'scaleout_plan.json',dict(target_evaluation_workers_per_machine=12,existing_workers_per_machine=8,additional_workers_per_machine=4,tasks=tasks,seed=112,role='Matched additional validation tasks, separate from the seed-111 remote full-roster cohort. Existing trials continue unchanged.'))
 def launch(name):
  f=jobs[name]
  with (f/'runner.log').open('ab') as log:
   children[name]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'supervisor.json'),'--',str(PY),str(R/'scripts/run_experiment_job_round509.py'),'--job',str(f/'job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
  starts[name]=starts.get(name,0)+1
 for name in jobs:launch(name)
 while True:
  for name,c in list(children.items()):
   if c.poll() is not None:c.wait();del children[name]
  results={}
  for name,f in jobs.items():
   rows=read(f/'manifest.json').get('rows',[]);done=[r for r in rows if r.get('valid') and r.get('reward') is not None];results[name]=dict(completed=len(done),planned=3,rewards={r['task']:r['reward'] for r in done})
   if len(done)<3 and name not in children and starts[name]<2:launch(name)
  phase='complete' if all(x['completed']==3 for x in results.values()) else 'running' if children else 'needs_attention'
  write(D/'scaleout_status.json',dict(at=time.time(),phase=phase,active=list(children),results=results))
  if phase!='running':break
  time.sleep(20)
 for c in children.values():c.wait()
if __name__=='__main__':main()
