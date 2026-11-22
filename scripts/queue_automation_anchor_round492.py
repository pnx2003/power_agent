"""Sequential per-model support calibration, without increasing inference caps."""
import fcntl,json,os,subprocess,time,sys
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT))
from scripts.queue_automation_tune_round488 import read,write,scores,references as original_references,comparison
R=ROOT/'artifacts/automation_anchor_round492_20261102';PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
def references():
 controls=original_references()
 controls['qwen35']['Sentry']=scores(ROOT/'artifacts/experiment_completion_round480_20261101/jobs/qwen35_automationbench_sentry_author_s111')
 return controls

def main():
 reg=read(R/'registration.json');jobs=reg['jobs'];active={};attempted=set();decisions={};env=dict(os.environ,PYTHONPATH=str(ROOT),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',TOKIO_WORKER_THREADS='1',RAYON_NUM_THREADS='1')
 for k in list(env):
  if k.lower() in ['http_proxy','https_proxy','all_proxy']:env.pop(k)
 def launch(j):
  f=Path(j['folder'])
  with (f/'coordinator.lock').open('a') as lock:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  with (f/'tune.log').open('a') as log:
   p=subprocess.Popen([str(PY),'-u',str(ROOT/'scripts/process_supervisor_round457.py'),'--state',str(f/'tune_supervisor.json'),'--',str(PY),'-u',str(ROOT/'scripts/run_automation_anchor_round492.py'),'--job',j['spec']],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
  active[j['id']]=p;attempted.add(j['id'])
 with (R/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   for name,p in list(active.items()):
    if p.poll() is not None:del active[name]
   controls=references();values={j['id']:scores(Path(j['folder'])) for j in jobs};checks={j['id']:{label:comparison(values[j['id']],c,reg['phases'][j['model']][j['phase']]) for label,c in controls[j['model']].items()} for j in jobs}
   for model in ['qwen35','glm']:
    owned=[j for j in jobs if j['model']==model]
    if any(j['id'] in active for j in owned):continue
    pilot=[j for j in owned if j['phase']=='pilot'];pending=[j for j in pilot if len(values[j['id']])<j['planned']]
    if pending:
     j=pending[0]
     external=read(Path(j['folder'])/'tune_supervisor.json')
     owner=external.get('supervisor_pid')
     if owner and external.get('exit_code') is None and Path('/proc',str(owner)).exists():continue
     if j['id'] not in attempted:launch(j)
     else:decisions[model]=dict(stage='pilot_incomplete',id=j['id'])
     continue
    if model not in decisions or decisions[model].get('stage')=='pilot_incomplete':
     eligible=[j for j in pilot if not j.get('diagnostic') and all(checks[j['id']][k].get('complete') for k in ['Base','FCD'])]
     eligible.sort(key=lambda j:-sum(v['score'] for v in values[j['id']].values()))
     decisions[model]=dict(stage='confirmation' if eligible else 'pilot_no_improvement',winner=eligible[0]['variant'] if eligible else None)
    decision=decisions[model];winner=decision.get('winner')
    if not winner:continue
    confirm=next(j for j in owned if (j['variant'],j['phase'])==(winner,'confirmation'))
    if len(values[confirm['id']])<confirm['planned']:
     if confirm['id'] not in attempted:launch(confirm)
     else:decision['stage']='confirmation_incomplete'
     continue
    primary=next(j for j in pilot if j['variant']==winner);merged={**values[primary['id']],**values[confirm['id']]};tasks=reg['phases'][model]['pilot']+reg['phases'][model]['confirmation'];paired={k:comparison(merged,v,tasks) for k,v in controls[model].items()}
    required=['Base','FCD']+(['Sentry'] if model=='qwen35' else [])
    if not all(paired[k].get('complete') and checks[confirm['id']][k].get('complete') for k in required):
     decision['stage']='waiting_matched_controls';decision['paired_confirmation']=paired;continue
    gate=all(checks[confirm['id']][k]['delta']>0 and paired[k]['delta']>0 for k in required)
    decision['paired_confirmation']=paired
    if gate:
     j=next(j for j in owned if (j['variant'],j['phase'])==(winner,'remaining'));decision['stage']='full'
     if len(values[j['id']])<j['planned'] and j['id'] not in attempted:launch(j)
     elif len(values[j['id']])==j['planned']:decision['stage']='full_complete'
    else:decision['stage']='confirmation_no_improvement'
   rows=[]
   for j in jobs:
    v=values[j['id']];rows.append(dict(id=j['id'],model=j['model'],variant=j['variant'],phase=j['phase'],completed=len(v),planned=j['planned'],mean=sum(t['score'] for t in v.values())/len(v) if v else None,full=sum(t['score']==1 for t in v.values()),comparisons=checks[j['id']],status=read(Path(j['folder'])/'status.json')))
   write(R/'status.json',dict(at=time.time(),active={k:p.pid for k,p in active.items()},decisions=decisions,results=rows,max_active_per_model=1,scope='AutomationBench only'))
   if not active and len(decisions)==2 and all(v['stage'] in ['pilot_no_improvement','confirmation_no_improvement','full_complete'] for v in decisions.values()):break
   time.sleep(30)
if __name__=='__main__':main()
