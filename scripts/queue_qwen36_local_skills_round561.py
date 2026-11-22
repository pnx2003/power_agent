"""Use the local Qwen service for matched difficult-case sampling diagnostics."""
import json,os,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen36_skills_phase_round560_20261110';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp561');q.write_text(json.dumps(x,indent=2));q.replace(p)
def main():
 env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')};env.update(PYTHONPATH=str(R),PYTHONUNBUFFERED='1',AGENTBAY_LOG_LEVEL='CRITICAL',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 names=['general_fcd','general_static','mild_fcd','mild_static'];tasks=['fix-build-agentops','llm-prefix-cache-replay','xlsx-recover-data'];children={};starts={};endpoint='http://109.22.117.207:18610'
 for i,name in enumerate(names):
  f=D/('local_'+name)/'diagnostic';j=read(D/name/'pilot/job.json');j.update(id=f'qwen36_local_{name}_diagnostic_s112',seed=112,tasks=tasks,folder=str(f),endpoint=endpoint,endpoints=[endpoint],port=39570+i,slot_directory=str(D/'local_request_slots'),endpoint_caps538={endpoint:8},concurrency=2,environment_preparation_limit=2)
  write(f/'job.json',j)
 write(D/'local_plan.json',dict(endpoint=endpoint,model='Qwen/Qwen3.6-35B-A3B',seed=112,tasks=tasks,arms=names,target_evaluation_workers=8,role='Paired difficult-case diagnostics on the local service. Separate from seed-111 remote full-roster evaluation; retain every valid result.'))
 def launch(name):
  f=D/('local_'+name)/'diagnostic'
  with (f/'runner.log').open('ab') as log:
   children[name]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'supervisor.json'),'--',str(PY),str(R/'scripts/run_experiment_job_round509.py'),'--job',str(f/'job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
  starts[name]=starts.get(name,0)+1
 for name in names:launch(name)
 while True:
  for name,c in list(children.items()):
   if c.poll() is not None:c.wait();del children[name]
  results={}
  for name in names:
   rows=read(D/('local_'+name)/'diagnostic/manifest.json').get('rows',[]);done=[r for r in rows if r.get('valid') and r.get('reward') is not None]
   results[name]=dict(completed=len(done),planned=3,rewards={r['task']:r['reward'] for r in done},running=[r['task'] for r in rows if r.get('phase')=='running'])
   if len(done)<3 and name not in children and starts[name]<2:launch(name)
  phase='complete' if all(x['completed']==3 for x in results.values()) else 'running' if children else 'needs_attention'
  write(D/'local_status.json',dict(at=time.time(),phase=phase,active=list(children),results=results))
  if phase!='running':break
  time.sleep(20)
 for c in children.values():c.wait()
if __name__=='__main__':main()
