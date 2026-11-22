"""Use spare Qwen3.5 capacity to replicate the confirmed Skills candidate."""
import copy,fcntl,json,os,socket,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'qwen35_skills_repeat_round531_20261106';P=A/'clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp531-'+str(os.getpid()));t.write_text(json.dumps(v,indent=2));t.replace(p)
def vals(f):return {r['task']:r['reward'] for r in read(f/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None}
def held(f):
 with (f/'coordinator.lock').open('a') as l:
  try:fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB);return False
  except BlockingIOError:return True
def main():
 D.mkdir(exist_ok=True)
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  primary=read(A/'exploration_window_round509_20261103/jobs/qwen35_skillsbench_coupled_recovery_pilot_s111/job.json');assert primary
  jobs=[]
  for name in ('method_seed777','sentry_repeat_stream0','sentry_repeat_stream1'):
   j=copy.deepcopy(primary);f=D/'jobs'/name;f.mkdir(parents=True,exist_ok=True)
   j.update(id='qwen35_skills_'+name,folder=str(f),tasks=list(j['seed_tasks']),seed=777,endpoints=['http://109.22.128.141:18600'],endpoint='http://109.22.128.141:18600',concurrency=8,environment_preparation_limit=4,environment_image='imgc-0ab5tdsjesr71dh6e')
   j.pop('deadline_epoch',None)
   if name.startswith('sentry'):
    i=int(name[-1]);j.update(policy='sentry_author',concurrency=1,environment_preparation_limit=1,tasks=j['tasks'][i::2],actor_temperature=.7,sentry_playbook_path=str(f/'playbook.json'),progress_profile=dict(errors=False,loops=False,adaptive=False,window=1,thought_temperature=.6,action_temperature=.6,thought_presence=0.,action_presence=0.,feedback_mode='typed',action_mode='base'));j.pop('skills509',None)
   if not (f/'job.json').exists():write(f/'job.json',j)
   jobs.append(j)
  write(D/'registration.json',dict(at=time.time(),jobs=jobs,protocol='Replicate the fixed Qwen3.5 coupled_recovery configuration already evaluated on81 tasks, with method seed777. Sentry independent repeat uses original author sampling and two isolated serial online streams, not reused Qwen3.6 playbooks or outcomes. Same canonical81 tasks and official budgets, healthy141 only, shared existing12 request slots. Retain all first-valid outcomes including zero. Does not replace seed111 results.'))
  env=dict(os.environ,PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL',PYTHONUNBUFFERED='1')
  for k in list(env):
   if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
  children={};retry={}
  while True:
   report=[];groups={'method':{},'sentry':{}}
   for j in jobs:
    f=Path(j['folder']);v=vals(f);key=j['id'];groups['sentry' if j['policy']=='sentry_author' else 'method'].update(v);p=children.get(key)
    if p is not None and p.poll() is not None:p.wait();del children[key];retry[key]=time.time()+60
    live=key in children or held(f)
    if len(v)<len(j['tasks']) and not live and time.time()>=retry.get(key,0):
     with socket.socket() as sock:sock.bind(('0.0.0.0',0));j['port']=sock.getsockname()[1]
     write(f/'job.json',j)
     with (f/'repeat531.log').open('a') as log:p=subprocess.Popen([str(P),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'repeat531_supervisor.json'),'--',str(P),str(R/'scripts/run_experiment_job_round509.py'),'--job',str(f/'job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
     children[key]=p;live=True
    report.append(dict(id=key,completed=len(v),planned=len(j['tasks']),running=live))
   names=groups['method'].keys()&groups['sentry'].keys();result=dict(at=time.time(),jobs=report,comparison=dict(n=len(names),method=sum(groups['method'][t] for t in names)/len(names) if names else None,sentry=sum(groups['sentry'][t] for t in names)/len(names) if names else None))
   write(D/'status.json',result)
   if all(x['completed']==x['planned'] for x in report) and not children:write(D/'terminal.json',result);break
   time.sleep(30)
if __name__=='__main__':main()
