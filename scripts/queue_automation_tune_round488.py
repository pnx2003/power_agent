"""Run Automation-only pilots; promote a matched improvement through confirmation to full."""
import fcntl,json,os,subprocess,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');A=ROOT/'artifacts';RUN=A/'automation_tune_round488_20261102';PY=A/'clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 temp=p.with_suffix('.tmp');temp.write_text(json.dumps(x,indent=2));temp.replace(p)
def scores(folder):
 vals={}
 for p in sorted(folder.glob('attempt*.completed.jsonl')):
  with p.open() as f:
   for line in f:
    if not line.endswith('\n'):continue
    x=json.loads(line);i=x.get('info') or {};i=json.loads(i) if isinstance(i,str) else i
    if not x.get('error') and not (x.get('_debug') or {}).get('errors') and i.get('task_name'):
     vals.setdefault(i['task_name'],dict(score=float(x['reward']),source=str(p)))
 return vals
refs={};refs_at=0
def references():
 global refs,refs_at
 if time.time()-refs_at<180:return refs
 refs={tag:{'Base':{},'FCD':{}} for tag in ['qwen35','glm']}
 for line in (ROOT/'paper/feedback_conditioned_sampling/data/task_results.jsonl').open():
  x=json.loads(line)
  if x['benchmark']=='AutomationBench' and x['model']=='qwen35' and x['method'] in ['Base','FCD','w/o adaptive strength','w/o loop trigger','temperature only']:refs['qwen35'].setdefault(x['method'],{})[x['task']]=dict(score=x['score'])
 for policy,label in [('fixed_base_s111_native','Base'),('auto_typed_balanced_p2468_s111','FCD')]:refs['glm'][label]=scores(A/'experiment_completion_round480_20261101/jobs'/f'glm_automationbench_{policy}')
 refs_at=time.time();return refs

def comparison(values,controls,tasks):
 shared=set(values)&set(controls)&set(tasks)
 if not shared:return dict(n=0,complete=False)
 n=len(shared);a=sum(values[t]['score'] for t in shared)/n;b=sum(controls[t]['score'] for t in shared)/n
 return dict(n=n,complete=n==len(tasks),candidate_mean=a,control_mean=b,delta=a-b,candidate_full=sum(values[t]['score']==1 for t in shared),control_full=sum(controls[t]['score']==1 for t in shared))
def eligible(checks,strict=True):
 selected={k:v for k,v in checks.items() if k in ['Base','FCD']}
 return all(v.get('complete') and v['delta']>(0 if strict else -1e-12) for v in selected.values())
def main():
 reg=read(RUN/'registration.json');jobs=reg['jobs'];active={};attempted=set();decisions={}
 env=dict(os.environ,PYTHONPATH=str(ROOT),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',TOKIO_WORKER_THREADS='1',RAYON_NUM_THREADS='1')
 for k in list(env):
  if k.lower() in ['http_proxy','https_proxy','all_proxy']:env.pop(k)
 def launch(j):
  f=Path(j['folder']);state=f/'tune_supervisor.json'
  with (f/'coordinator.lock').open('a') as lock:
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:return
  with (f/'tune.log').open('a') as log:
   p=subprocess.Popen([str(PY),'-u',str(ROOT/'scripts/process_supervisor_round457.py'),'--state',str(state),'--',str(PY),'-u',str(ROOT/'scripts/run_automation_tune_round488.py'),'--job',j['spec']],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
  active[j['id']]=p;attempted.add(j['id'])
 with (RUN/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   for name,p in list(active.items()):
    if p.poll() is not None:del active[name]
   controls=references();values={j['id']:scores(Path(j['folder'])) for j in jobs};rows=[];checks={}
   for j in jobs:
    v=values[j['id']];tasks=reg['phases'][j['model']][j['phase']];checks[j['id']]={label:comparison(v,c,tasks) for label,c in controls[j['model']].items()}
    rows.append(dict(id=j['id'],model=j['model'],phase=j['phase'],variant=j['variant'],completed=len(v),planned=j['planned'],mean=sum(x['score'] for x in v.values())/len(v) if v else None,full=sum(x['score']==1 for x in v.values()),comparisons=checks[j['id']],status=read(Path(j['folder'])/'status.json')))
    if j['phase']=='pilot' and j['id'] not in attempted and len(v)<j['planned']:launch(j)
   for tag in ['qwen35','glm']:
    pilots=[j for j in jobs if j['model']==tag and j['phase']=='pilot']
    if not all(len(values[j['id']])==j['planned'] for j in pilots):continue
    if tag not in decisions:
     if not all(all(c.get('complete') for k,c in checks[j['id']].items() if k in ['Base','FCD']) for j in pilots):continue
     qualified=[j for j in pilots if checks[j['id']]['Base'].get('complete') and checks[j['id']]['Base'].get('delta',0)>0]
     qualified.sort(key=lambda j:(-sum(v['score'] for v in values[j['id']].values()),-sum(v['score']==1 for v in values[j['id']].values())))
     decisions[tag]=dict(winner=qualified[0]['variant'] if qualified else None,stage='confirmation' if qualified else 'pilot_no_improvement')
    winner=decisions[tag]['winner']
    if winner is None:continue
    confirm=next(j for j in jobs if (j['model'],j['variant'],j['phase'])==(tag,winner,'confirmation'))
    if confirm['id'] not in attempted and len(values[confirm['id']])<confirm['planned']:launch(confirm)
    if len(values[confirm['id']])!=confirm['planned']:continue
    if not all(c.get('complete') for k,c in checks[confirm['id']].items() if k in ['Base','FCD']):continue
    pilot=next(j for j in pilots if j['variant']==winner);merged={**values[pilot['id']],**values[confirm['id']]};combined_tasks=reg['phases'][tag]['pilot']+reg['phases'][tag]['confirmation'];merged_checks={label:comparison(merged,c,combined_tasks) for label,c in controls[tag].items()}
    if checks[confirm['id']]['Base'].get('delta',0)>0 and eligible(merged_checks):
     remaining=next(j for j in jobs if (j['model'],j['variant'],j['phase'])==(tag,winner,'remaining'));decisions[tag]['stage']='full'
     if remaining['id'] not in attempted and len(values[remaining['id']])<remaining['planned']:launch(remaining)
    else:decisions[tag]['stage']='confirmation_no_improvement'
   write(RUN/'status.json',dict(at=time.time(),active={k:p.pid for k,p in active.items()},decisions=decisions,results=rows,scope='AutomationBench only',references_refreshed_at=refs_at))
   if not active and len(decisions)==2:break
   # Leave a visible waiting state if an evaluation failed; no endless resampling.
   if not active and any(j['phase']=='pilot' and j['id'] in attempted and len(values[j['id']])<j['planned'] for j in jobs):break
   time.sleep(30)
if __name__=='__main__':main()
