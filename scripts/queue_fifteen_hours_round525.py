"""Dispatch fixed missing-only chunks for fifteen hours without stopping model services."""
import fcntl,json,os,socket,subprocess,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'fifteen_hour_queue_round525_20261105';PY=A/'clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,v):
 t=p.with_name(p.name+'.tmp525');t.write_text(json.dumps(v,indent=2));t.replace(p)
def held(f):
 with (f/'coordinator.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);return False
  except BlockingIOError:return True
def values(j):
 f=Path(j['folder'])
 if j['benchmark']=='automationbench':return {k:v['score'] for k,v in outcomes(f).items()}
 return {r['task']:r['reward'] for r in read(f/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None}
def old36_count():
 return sum(sum(bool(r.get('valid')) for r in read(A/f'exploration_window_round509_20261103/jobs/qwen36_skillsbench_coupled_recovery_{p}_s111/manifest.json').get('rows',[])) for p in ('pilot','confirmation','remaining'))
def main():
 reg=read(D/'registration.json');children={};starts={};empty={};before={};retry={};promoted=set();decisions={}
 env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',AGENTBAY_LOG_LEVEL='CRITICAL')
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 controls={}
 for line in (R/'paper/feedback_conditioned_sampling/data/task_results.jsonl').open():
  x=json.loads(line)
  if x['model']=='qwen35' and x['benchmark']=='AutomationBench':controls.setdefault(x['method'],{})[x['task']]=x['score']
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   rows=[];now=time.time();count36=old36_count()
   for j in sorted(reg['jobs'],key=lambda j:j['priority']):
    key=j['id'];f=Path(j['folder']);v=values(j);n=len(v);p=children.get(key)
    if p is not None and p.poll() is not None:
     p.wait();empty[key]=empty.get(key,0)+1 if n==before[key] else 0;del children[key];retry[key]=now+min(900,30*2**min(empty[key],5))
    spec=read(Path(j['spec']));planned=len(spec['tasks'])
    if j.get('promotion_budget_variant') and n>=len(j['pilot_tasks']) and key not in promoted:
     tasks=set(j['pilot_tasks']);candidate=sum(v[t] for t in tasks)/len(tasks)
     scores={label:sum(c[t] for t in tasks)/len(tasks) for label,c in controls.items() if tasks<=set(c)}
     success=all(candidate>score for score in scores.values()) and len(scores)>=3
     decisions[key]=dict(at=now,candidate=candidate,controls=scores,promoted=success,category='expanded_budget_diagnostic')
     if success:
      spec['tasks']=spec['seed_tasks'];spec['concurrency']=12;write(Path(j['spec']),spec);planned=600
     promoted.add(key)
    live=key in children or held(f);ready=count36>=j.get('start_when_qwen36_existing_at_least',0)
    if n<planned and not live and now<reg['deadline_epoch'] and now>=retry.get(key,0) and ready:
     with socket.socket() as sock:sock.bind(('0.0.0.0',0));spec['port']=sock.getsockname()[1]
     if j.get('serial_sentry'):
      spec.update(gateway_script=str(R/'scripts/sentry_skills_gateway_round525.py'),endpoint='http://109.22.128.141:18600',endpoints=['http://109.22.128.141:18600','http://109.22.128.168:18600','http://109.22.128.147:18600'])
     write(Path(j['spec']),spec)
     command=[str(PY),str(R/'scripts'/j['runner']),'--job',j['spec']]
     if j.get('serial_sentry'):command+=['--stream']
     with (f/'queue525.log').open('a') as log:
      p=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'queue525_supervisor.json'),'--',*command],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
     children[key]=p;starts[key]=starts.get(key,0)+1;before[key]=n;live=True
    rows.append(dict(id=key,completed=n,planned=planned,reused=j.get('reused',0),mean=sum(v.values())/n if n else None,running=live,starts=starts.get(key,0),empty_restarts=empty.get(key,0),waiting_for_existing_qwen36=not ready,remaining_hours=max(0,(reg['deadline_epoch']-now)/3600)))
   write(D/'status.json',dict(at=now,deadline_epoch=reg['deadline_epoch'],jobs=rows,decisions=decisions,existing_qwen36_completed=count36))
   if now>=reg['deadline_epoch'] and not children:break
   time.sleep(20)
  write(D/'terminal.json',dict(at=time.time(),jobs=rows,decisions=decisions,model_services_preserved=True))
if __name__=='__main__':main()
