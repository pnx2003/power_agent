"""Resume registered exploration and a paired seed on currently idle services."""
import copy,fcntl,json,os,socket,subprocess,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'idle_capacity_round529_20261106';B=A/'exploration_window_round509_20261103/jobs';P=A/'clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp529-'+str(os.getpid()));t.write_text(json.dumps(v,indent=2));t.replace(p)
def held(f):
 with (f/'coordinator.lock').open('a') as l:
  try:fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB);return False
  except BlockingIOError:return True
def main():
 D.mkdir(exist_ok=True)
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);jobs=[]
  for variant in ('warm_reason08','cool_action03'):
   f=B/f'qwen35_automationbench_{variant}_pilot_s111';j=read(f/'job.json');assert j
   if not held(f):
    j.update(endpoints=['http://109.22.128.141:18600'],endpoint='http://109.22.128.141:18600',concurrency=6,backfill_slots=12,backfill_load_ceiling=12,dispatch_chunk=48,reply_token_cap=65536);j.pop('deadline_epoch',None);write(f/'job.json',j)
   jobs.append(j)
  f=B/'glm_automationbench_base_full_s777';j=read(f/'job.json');assert j
  if not held(f):j['concurrency']=16;write(f/'job.json',j)
  jobs.append(j)
  j=copy.deepcopy(read(B/'glm_automationbench_reason09_action04_pilot_s111/job.json'));f=D/'jobs/glm_reason09_action04_full_s777';f.mkdir(parents=True,exist_ok=True)
  j.update(id='glm_automationbench_reason09_action04_full_s777',folder=str(f),seed=777,tasks=list(j['seed_tasks']),concurrency=16);j.pop('deadline_epoch',None)
  if not (f/'job.json').exists():write(f/'job.json',j)
  jobs.append(j)
  write(D/'registration.json',dict(at=time.time(),jobs=jobs,protocol='Existing authorizations: continue Qwen3.5 Automation parameter exploration and use spare GLM capacity for paired Base/main extra seed777. GLM main configuration fixed to existing full600 reason09_action04 candidate. Original50-step/65536-token budget. Keep valid outcomes including0. Route Qwen3.5 only to currently healthy141; other models and existing jobs continue.'))
  env=dict(os.environ,PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL',PYTHONUNBUFFERED='1')
  for k in list(env):
   if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
  children={};retry={}
  while True:
   report=[]
   for j in jobs:
    f=Path(j['folder']);v=outcomes(f);key=j['id'];p=children.get(key)
    if p is not None and p.poll() is not None:p.wait();del children[key];retry[key]=time.time()+60
    live=key in children or held(f)
    if len(v)<len(j['tasks']) and not live and time.time()>=retry.get(key,0):
     with socket.socket() as sock:sock.bind(('0.0.0.0',0));j['port']=sock.getsockname()[1]
     write(f/'job.json',j)
     runner='run_automation_budget_round525.py' if j['tag']=='qwen35' else 'run_experiment_job_round509.py'
     with (f/'idle529.log').open('a') as log:p=subprocess.Popen([str(P),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'idle529_supervisor.json'),'--',str(P),str(R/'scripts'/runner),'--job',str(f/'job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
     children[key]=p;live=True
    report.append(dict(id=key,tag=j['tag'],completed=len(v),planned=len(j['tasks']),running=live))
   write(D/'status.json',dict(at=time.time(),jobs=report))
   if all(x['completed']==x['planned'] for x in report) and not children:break
   time.sleep(30)
if __name__=='__main__':main()
