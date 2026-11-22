"""Run fixed phase anchors with matched controls and disjoint confirmation."""
import json,os,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen36_skills_phase_round560_20261110';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2));q.replace(p)
def outcomes(name,stage):return {r['task']:r for r in read(D/name/stage/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None}
def score(rows):return sum(r['reward'] for r in rows.values())
def main():
 plan=read(D/'plan.json');children={};starts={};stage='pilot';winner=None;pair=[]
 env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')};env.update(PYTHONPATH=str(R),PYTHONUNBUFFERED='1',AGENTBAY_LOG_LEVEL='CRITICAL',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 def launch(name,phase):
  key=f'{name}/{phase}';folder=D/key
  if key in children or starts.get(key,0)>=2:return
  with (folder/'runner.log').open('ab') as log:
   children[key]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(folder/'supervisor.json'),'--',str(PY),str(R/'scripts/run_experiment_job_round509.py'),'--job',str(folder/'job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
  starts[key]=starts.get(key,0)+1
 def prepare(name,phase,tasks,port,concurrency):
  job=read(D/name/'pilot/job.json');job.update(id=f'qwen36_skills_{name}_{phase}_s111',folder=str(D/name/phase),tasks=tasks,port=port,concurrency=concurrency,environment_preparation_limit=min(4,concurrency));write(D/name/phase/'job.json',job)
 for name in plan['configs']:launch(name,'pilot')
 while True:
  for key,child in list(children.items()):
   if child.poll() is not None:child.wait();del children[key]
  if stage=='pilot':
   for name in plan['configs']:
    if len(outcomes(name,'pilot'))<3:launch(name,'pilot')
   if all(len(outcomes(n,'pilot'))==3 for n in plan['configs']):
    candidates=[n for n in plan['configs'] if n.endswith('_fcd') and sum(r['reward']>0 for r in outcomes(n,'pilot').values())>=2]
    if not candidates:stage='no_qualified_candidate'
    else:
     winner=max(candidates,key=lambda n:score(outcomes(n,'pilot')));pair=[winner,winner.replace('_fcd','_static')]
     for i,name in enumerate(pair):prepare(name,'confirmation',plan['confirmation_tasks'],39565+i,3);launch(name,'confirmation')
     stage='confirmation'
  elif stage=='confirmation':
   for name in pair:
    if len(outcomes(name,'confirmation'))<6:launch(name,'confirmation')
   if all(len(outcomes(n,'confirmation'))==6 for n in pair):
    fcd=outcomes(pair[0],'confirmation');control=outcomes(pair[1],'confirmation')
    if (sum(r['reward']>0 for r in fcd.values())>=2 and score(fcd)>=score(control)) or read(D/'full_validation_override.json').get('continue_full_comparison'):
     remaining=[t for t in plan['canonical_tasks'] if t not in plan['pilot_tasks']+plan['confirmation_tasks']]
     for i,name in enumerate(pair):prepare(name,'remaining',remaining,39567+i,6);launch(name,'remaining')
     stage='full_rosters'
    else:stage='confirmation_not_met'
  elif stage=='full_rosters':
   for name in pair:
    if len(outcomes(name,'remaining'))<72:launch(name,'remaining')
   if all(len(outcomes(n,'remaining'))==72 for n in pair):stage='complete'
  summary={n:{p:dict(completed=len(outcomes(n,p)),reward_sum=score(outcomes(n,p))) for p in ['pilot','confirmation','remaining']} for n in plan['configs']}
  write(D/'status.json',dict(at=time.time(),stage=stage,winner=winner,active=list(children),results=summary))
  if stage in ['no_qualified_candidate','confirmation_not_met','complete']:break
  if not children:write(D/'attention.json',dict(reason='All retry budgets exhausted',stage=stage));break
  time.sleep(20)
 for child in children.values():child.wait()
if __name__=='__main__':main()
