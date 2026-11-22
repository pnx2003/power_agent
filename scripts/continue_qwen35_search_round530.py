"""Finish the registered Qwen3.5 pilots, then confirm a fixed configuration."""
import copy,fcntl,json,os,socket,subprocess,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';B=A/'exploration_window_round509_20261103/jobs';D=A/'qwen35_search_round530_20261106';P=A/'clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp530-'+str(os.getpid()));t.write_text(json.dumps(x,indent=2));t.replace(p)
def held(f):
 with (f/'coordinator.lock').open('a') as l:
  try:fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB);return False
  except BlockingIOError:return True
def vals(j):return {k:v['score'] for k,v in outcomes(Path(j['folder'])).items()}
def main():
 D.mkdir(exist_ok=True)
 with (D/'queue.lock').open('a') as l:
  fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
  variants=['cool_action04','warm_reason08','cool_action03','long_recovery','precision03_short','precision05_short','reason09_action04','reason07_no_clean_penalty']
  jobs={}
  for name in variants:
   for phase in ('pilot','confirmation','remaining'):
    j=read(B/f'qwen35_automationbench_{name}_{phase}_s111/job.json');assert j
    jobs[(name,phase)]=j
  controls={}
  for line in (R/'paper/feedback_conditioned_sampling/data/task_results.jsonl').open():
   x=json.loads(line)
   if x['model']=='qwen35' and x['benchmark']=='AutomationBench' and x['method'] in ('Base','FCD','Sentry'):controls.setdefault(x['method'],{})[x['task']]=x['score']
  write(D/'registration.json',dict(at=time.time(),jobs=list(jobs.values()),protocol='Continue only registered, unfinished Qwen3.5 Automation pilots. Two jobs x6 actors on healthy141, shared12 slots and global load ceiling12. Preserve prior valid scores including0. Select one complete pilot above same-task Base and frozen FCD; independent confirmation before remaining504. Full-run conclusions require identical configuration. Other models untouched.'))
  env=dict(os.environ,PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL',PYTHONUNBUFFERED='1')
  for k in list(env):
   if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
  children={};retry={};active=[(n,'pilot') for n in variants];stage='pilot';winner=None
  while True:
   report=[];live_count=sum(held(Path(jobs[k]['folder'])) or k in children and children[k].poll() is None for k in active)
   for key in active:
    j=jobs[key];f=Path(j['folder']);v=vals(j);p=children.get(key)
    if p is not None and p.poll() is not None:p.wait();del children[key];retry[key]=time.time()+60
    live=held(f) or key in children
    if len(v)<len(j['tasks']) and not live and live_count<2 and time.time()>=retry.get(key,0):
     j=copy.deepcopy(j);j.update(endpoints=['http://109.22.128.141:18600'],endpoint='http://109.22.128.141:18600',concurrency=6,backfill_slots=12,backfill_load_ceiling=12,dispatch_chunk=128,reply_token_cap=65536);j.pop('deadline_epoch',None)
     with socket.socket() as sock:sock.bind(('0.0.0.0',0));j['port']=sock.getsockname()[1]
     write(f/'job.json',j);jobs[key]=j
     with (f/'search530.log').open('a') as log:p=subprocess.Popen([str(P),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'search530_supervisor.json'),'--',str(P),str(R/'scripts/run_automation_budget_round525.py'),'--job',str(f/'job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
     children[key]=p;live=True;live_count+=1
    checks={label:sum(v[t]-c[t] for t in v.keys()&c.keys())/len(v.keys()&c.keys()) for label,c in controls.items() if v.keys()&c.keys()}
    report.append(dict(variant=key[0],phase=key[1],completed=len(v),planned=len(j['tasks']),mean=sum(v.values())/len(v) if v else None,deltas=checks,running=live))
   write(D/'status.json',dict(at=time.time(),stage=stage,winner=winner,jobs=report))
   if all(r['completed']==r['planned'] for r in report) and not children:
    eligible=[r for r in report if r['deltas'].get('Base',-1)>0 and r['deltas'].get('FCD',-1)>0]
    if stage=='pilot' and eligible:winner=max(eligible,key=lambda r:r['mean'])['variant'];active=[(winner,'confirmation')];stage='confirmation'
    elif stage=='confirmation' and eligible:active=[(winner,'remaining')];stage='full_completion'
    else:write(D/'terminal.json',dict(at=time.time(),stage=stage,winner=winner,jobs=report));break
   time.sleep(30)
if __name__=='__main__':main()
