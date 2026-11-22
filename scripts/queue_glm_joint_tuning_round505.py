"""Validate parameter candidates against Base, then complete qualified configurations."""
import fcntl,json,os,signal,subprocess,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/glm_joint_tuning_round505_20261103';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def scores(j):
 if j['benchmark']=='automation':return outcomes(Path(j['folder']))
 rows=read(Path(j['folder'])/'manifest.json').get('rows',[])
 return {r['task']:{'score':float(r['reward'])} for r in rows if r.get('valid') and r.get('reward') is not None}
def compare(v,c,tasks):
 names=set(v)&set(c)&set(tasks);n=len(names)
 return dict(n=n,complete=n==len(tasks),candidate_mean=sum(v[t]['score'] for t in names)/n if n else None,control_mean=sum(c[t]['score'] for t in names)/n if n else None,delta=sum(v[t]['score']-c[t]['score'] for t in names)/n if n else None,candidate_full=sum(v[t]['score']>=1 for t in names),control_full=sum(c[t]['score']>=1 for t in names))
def main():
 reg=read(D/'registration.json');env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RESEARCH_BACKGROUND_JOB='1');children={};admitted=set();rejected={'skills':set(),'automation':set()};winners={};stages={}
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  def launch(j):
   if j['id'] in admitted:return
   if len(scores(j))==j['planned']:admitted.add(j['id']);return
   f=Path(j['folder'])
   with (f/'joint505.log').open('a') as log:
    p=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'supervisor505.json'),'--',str(PY),str(R/'scripts'/j['runner']),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
   children[j['id']]=p;admitted.add(j['id'])
  for j in reg['jobs']:
   if j['phase']=='pilot':launch(j)
  controls={'skills':{},'automation':{}}
  F=R/'artifacts/experiment_completion_round480_20261101/jobs';S=R/'artifacts/glm_baselines_round403_20261027/jobs'
  for suffix,label in [('fixed_base_s111_native','Base'),('auto_typed_balanced_p2468_s111','FCD')]:controls['automation'][label]=outcomes(F/f'glm_automationbench_{suffix}')
  for suffix,label in [('fixed_base','Base'),('typed_adaptive_stall','FCD')]:
   rs=read(S/f'skillsbench_{suffix}_s111/manifest.json')['rows'];controls['skills'][label]={r['task']:{'score':float(r['reward'])} for r in rs if r.get('valid')}
  while time.time()<reg['deadline_epoch']:
   values={j['id']:scores(j) for j in reg['jobs']};rows=[];checks={}
   for j in reg['jobs']:
    tasks=reg[j['benchmark']+'_phases'][j['phase']];v=values[j['id']];paired={k:compare(v,c,tasks) for k,c in controls[j['benchmark']].items()};checks[j['id']]=paired
    rows.append(dict(id=j['id'],benchmark=j['benchmark'],variant=j['variant'],phase=j['phase'],n=len(v),planned=j['planned'],comparisons=paired,process_exit=children[j['id']].poll() if j['id'] in children else None))
   def complete(j):return len(values[j['id']])==j['planned']
   def qualified(j):
    c=checks[j['id']]['Base'];return c['complete'] and c['delta']>0 and c['candidate_full']>=c['control_full']
   for benchmark in ['automation','skills']:
    jobs=[j for j in reg['jobs'] if j['benchmark']==benchmark];pilots=[j for j in jobs if j['phase']=='pilot'];stage='pilot_running'
    if all(complete(j) for j in pilots):
     viable=[j for j in pilots if qualified(j) and j['variant'] not in rejected[benchmark]]
     if not viable:stage='no_qualified_candidate'
     else:
      winner=max(viable,key=lambda j:checks[j['id']]['Base']['candidate_mean'])['variant'];winners[benchmark]=winner
      conf=next(j for j in jobs if j['variant']==winner and j['phase']=='confirmation');stage='confirmation_running';launch(conf)
      if complete(conf):
       if qualified(conf):
        rem=next(j for j in jobs if j['variant']==winner and j['phase']=='remaining');launch(rem);stage='remaining_running' if not complete(rem) else 'full_complete'
       else:rejected[benchmark].add(winner);stage='confirmation_rejected_try_next_qualified_pilot'
    relevant=[j for j in jobs if j['id'] in admitted and not complete(j)]
    if relevant and all(j['id'] in children and children[j['id']].poll() is not None for j in relevant):stage='needs_attention'
    stages[benchmark]=stage
   active={k:p.pid for k,p in children.items() if p.poll() is None};write(D/'status.json',dict(at=time.time(),stages=stages,winners=winners,rejected={k:sorted(v) for k,v in rejected.items()},active=active,jobs=rows,deadline_epoch=reg['deadline_epoch'],original_runs_stopped=False))
   if all(s in ['full_complete','no_qualified_candidate','needs_attention'] for s in stages.values()):break
   time.sleep(20)
  stopped=[]
  for k,p in children.items():
   if p.poll() is None:p.send_signal(signal.SIGTERM);stopped.append(k)
  for p in children.values():p.wait()
  write(D/'terminal.json',dict(at=time.time(),stages=stages,winners=winners,stopped_supplementary_jobs=stopped,model_services_stopped=False,original_runs_stopped=False))
if __name__=='__main__':main()
