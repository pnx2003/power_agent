"""Ordered 39-hour queue: adopt live work, finish controls, validate candidates."""
import fcntl,json,os,signal,subprocess,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'exploration_window_round509_20261103';PY=A/'clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,v):
 t=p.with_name(p.name+'.tmp509');t.write_text(json.dumps(v,indent=2));t.replace(p)
def values(j):
 f=Path(j['folder'])
 if j['benchmark']=='automationbench':return {t:v['score'] for t,v in outcomes(f).items()}
 if j['benchmark']=='terminalbench':return read(f/'terminal_scores.json').get('scores',{})
 return {r['task']:float(r['reward']) for r in read(f/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None}
def held(f):
 with (f/'coordinator.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);return False
  except BlockingIOError:return True
def stop_state(state):
 s=read(state);pid=s.get('supervisor_pid');cmd=Path(f'/proc/{pid}/cmdline')
 if pid and cmd.exists() and str(state).encode() in cmd.read_bytes().split(b'\0') and b'process_supervisor_round457.py' in cmd.read_bytes():os.kill(pid,signal.SIGTERM);return pid
 return None
def main():
 reg=read(D/'registration.json');deadline=reg['deadline_epoch'];jobs=reg['jobs'];children={};starts={};last={};retry_after={};failures={}
 env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RESEARCH_BACKGROUND_JOB='1',AGENTBAY_LOG_LEVEL='CRITICAL')
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 # Existing evaluations keep their folders, policy, task order and playbook.
 maintenance=[]
 for file in [A/'full_validation_round507_20261103/registration.json',A/'qwen_dual_search_round506_20261103/registration.json',A/'glm_joint_tuning_round505_20261103/registration.json']:
  rr=read(file)
  for j in rr.get('jobs',[])+rr.get('sentry_jobs',[]):
   if file.parent.name.startswith('full_validation') or j.get('benchmark')=='sentry' or j.get('benchmark')=='skills' and j.get('phase')=='pilot' and values(dict(j,benchmark='skillsbench')):
    tag='glm' if j['id'].startswith('glm') else 'qwen35';bench='skillsbench' if j.get('benchmark') in ('skills','sentry') else 'automationbench'
    maintenance.append(dict(j,tag=tag,benchmark=bench,kind='maintenance',variant='existing',phase='full',tasks=read(Path(j['spec'])).get('tasks',[])))
 seen={j['folder'] for j in jobs};maintenance=[j for j in maintenance if j['folder'] not in seen];jobs+=maintenance
 write(D/'adopted_jobs.json',maintenance)
 controls={tag:{b:{} for b in ('automationbench','skillsbench')} for tag in reg['models']}
 def refresh_controls(vs):
  for c in controls.values():
   for b in c.values():b.clear()
  for line in (R/'paper/feedback_conditioned_sampling/data/task_results.jsonl').open():
   x=json.loads(line);b={'AutomationBench':'automationbench','SkillsBench':'skillsbench'}.get(x['benchmark'])
   if b and x['model'] in controls:controls[x['model']][b].setdefault(x['method'],{})[x['task']]=x['score']
  for j in jobs:
   if j['tag']=='qwen36' and j['kind']=='formal' and j['benchmark'] in controls['qwen36']:
    controls['qwen36'][j['benchmark']]['Base' if j['variant']=='base' else 'FCD']=vs[j['id']]
 def paired(j,vs):
  v=vs[j['id']];result={}
  for label,c in controls[j['tag']][j['benchmark']].items():
   if label not in ('Base','FCD','Sentry') and not (j['benchmark']=='skillsbench' and j['tag']=='qwen35'):continue
   ts=[t for t in j['tasks'] if t in v and t in c];n=len(ts)
   result[label]=dict(n=n,complete=n==len(j['tasks']),mean=sum(v[t] for t in ts)/n if n else None,control_mean=sum(c[t] for t in ts)/n if n else None,delta=sum(v[t]-c[t] for t in ts)/n if n else None,full=sum(v[t]>=1-1e-9 for t in ts),control_full=sum(c[t]>=1-1e-9 for t in ts))
  return result
 def qualifies(j,vs):
  p=paired(j,vs);required=[x for k,x in p.items() if k!='Sentry']
  return bool(required) and all(x['complete'] and x['delta']>0 and x['full']>=x['control_full'] for x in required)
 def launch(j,vs):
  key=j['id'];f=Path(j['folder']);n=len(vs[key])
  if n>=j['planned'] or key in children and children[key].poll() is None:return
  if held(f):return
  if time.time()<retry_after.get(key,0):return
  # A restarted controller must not race the prior owner's cleanup.
  with (f/'window509.log').open('a') as log:
   child=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'window509_supervisor.json'),'--',str(PY),str(R/'scripts'/j['runner']),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
  children[key]=child;starts[key]=starts.get(key,0)+1;retry_after[key]=time.time()+180
 def busy(j):return held(Path(j['folder'])) or j['id'] in children and children[j['id']].poll() is None
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while time.time()<deadline:
   vs={j['id']:values(j) for j in jobs};now=time.time();refresh_controls(vs);decisions=[]
   for j in jobs:
    n=len(vs[j['id']]);previous=last.setdefault(j['id'],(n,now))
    if previous[0]!=n:last[j['id']]=(n,now)
    if j['kind']=='maintenance' or j['kind'] in ('formal','ablation'):
     if j['tag']!='qwen36' or read(D/'readiness.json').get('passed'):launch(j,vs)
    # A stalled Skills coordinator with failed preparations is scoped to its
    # own tree. First-valid outcomes and running attempt files are preserved.
    if j['benchmark']=='skillsbench' and busy(j) and n<j['planned'] and now-last[j['id']][1]>1200:
     workers=read(Path(j['folder'])/'retry_controller_round315.json').get('workers',{})
     failed=[w for w in workers.values() if w.get('phase')=='failed']
     if failed:
      signaled=[]
      for state in Path(j['folder']).glob('*supervisor*.json'):
       pid=stop_state(state)
       if pid:signaled.append(pid)
      if signaled:
       with (D/'recoveries.jsonl').open('a') as out:out.write(json.dumps(dict(at=now,id=j['id'],preserved=n,failed_workers=len(failed),supervisors=signaled))+'\n')
       last[j['id']]=(n,now);retry_after[j['id']]=now+45
   for tag in reg['models']:
    required=[j for j in jobs if j['tag']==tag and j['kind'] in ('formal','ablation')]
    if not all(len(vs[j['id']])>=j['planned'] for j in required):decisions.append(dict(tag=tag,stage='finish_base_main_or_ablations_first'));continue
    for bench in ('automationbench','skillsbench'):
     group=[j for j in jobs if j['tag']==tag and j['benchmark']==bench and j['kind']=='search'];pilots=[j for j in group if j['phase']=='pilot'];active=[j for j in group if len(vs[j['id']])<j['planned'] and busy(j)]
     limit=2;slots=max(0,limit-len(active));next_jobs=[]
     for p in pilots:
      if len(vs[p['id']])<p['planned']:
       if not busy(p):next_jobs.append(p)
       continue
      conf=next(j for j in group if j['variant']==p['variant'] and j['phase']=='confirmation')
      rem=next(j for j in group if j['variant']==p['variant'] and j['phase']=='remaining')
      if qualifies(p,vs):
       if len(vs[conf['id']])<conf['planned']:
        if not busy(conf):next_jobs.insert(0,conf)
       elif qualifies(conf,vs) and len(vs[rem['id']])<rem['planned'] and not busy(rem):next_jobs.insert(0,rem)
     for j in next_jobs[:slots]:launch(j,vs)
     decisions.append(dict(tag=tag,benchmark=bench,pilots_complete=sum(len(vs[j['id']])>=j['planned'] for j in pilots),pilots_planned=len(pilots),active=[j['id'] for j in active],eligible=[j['id'] for j in next_jobs]))
   # Seeds wait until all required and selected full evaluations finish.
   core=[j for j in jobs if j['kind'] in ('formal','ablation','maintenance')]
   pilots=[j for j in jobs if j['kind']=='search' and j['phase']=='pilot']
   searches_done=all(len(vs[j['id']])>=j['planned'] for j in pilots) and not any(busy(j) for j in jobs if j['kind']=='search')
   if searches_done and all(len(vs[j['id']])>=j['planned'] for j in core):
    for tag in reg['models']:
     seeds=[j for j in jobs if j['kind']=='extra_seed' and j['tag']==tag];active=sum(busy(j) for j in seeds)
     for j in [x for x in seeds if len(vs[x['id']])<x['planned'] and not busy(x)][:max(0,2-active)]:launch(j,vs)
   rows=[]
   for j in jobs:
    v=vs[j['id']];n=len(v);row=dict(id=j['id'],tag=j['tag'],benchmark=j['benchmark'],kind=j['kind'],phase=j['phase'],completed=n,planned=j['planned'],mean=sum(v.values())/n if n else None,fully_correct=sum(x>=1-1e-9 for x in v.values()),running=busy(j),starts=starts.get(j['id'],0))
    if n and j['kind']=='search':row['comparisons']=paired(j,vs)
    rows.append(row)
   write(D/'status.json',dict(at=now,deadline_epoch=deadline,remaining_hours=(deadline-now)/3600,decisions=decisions,jobs=rows,owned_active={k:p.pid for k,p in children.items() if p.poll() is None}))
   for child in children.values():
    if child.poll() is not None:child.wait()
   time.sleep(45)
  stopped=[]
  for key,p in children.items():
   if p.poll() is None:p.send_signal(signal.SIGTERM);stopped.append(key)
  for p in children.values():p.wait()
  write(D/'terminal.json',dict(at=time.time(),phase='39_hour_window_finished',stopped=stopped,model_services_stopped=False))
if __name__=='__main__':main()
