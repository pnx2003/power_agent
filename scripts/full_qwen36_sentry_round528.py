"""Unconditional full Qwen3.6 method evaluation and same-model Sentry controls."""
import copy,fcntl,json,os,socket,subprocess,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'qwen36_full_sentry_round528_20261106';P=A/'clawarena_team_env_round305/bin/python';F=A/'qwen36_finish_repair_round526_20261106/repair_pipeline'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp528-'+str(os.getpid()));tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def held(f):
 with (f/'coordinator.lock').open('a') as l:
  try:fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB);return False
  except BlockingIOError:return True
def values(j):
 f=Path(j['folder'])
 if j['benchmark']=='automationbench':return {k:v['score'] for k,v in outcomes(f).items()}
 return {r['task']:r['reward'] for r in read(f/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None}
def register():
 jobs=[]
 for phase in ('pilot','confirmation','remaining'):
  j=read(F/f'jobs/mild_feedback_{phase}/job.json');assert j['skills509']['window']==1
  jobs.append(dict(role='skills_method',spec=str(Path(j['folder'])/'job.json'),job=j))
 template=copy.deepcopy(j);tasks=list(template['seed_tasks'])
 for i in range(2):
  q=copy.deepcopy(template);folder=D/f'jobs/skills_sentry_stream{i}';folder.mkdir(parents=True,exist_ok=True)
  q.update(id=f'qwen36_skills_sentry_author_stream{i}_s111',folder=str(folder),tasks=tasks[i::2],policy='sentry_author',concurrency=1,environment_preparation_limit=1,actor_temperature=.7,sentry_playbook_path=str(folder/'playbook.json'),memory_protocol='Two independent serial online streams, isolated new Qwen3.6 playbooks',progress_profile=dict(errors=False,loops=False,adaptive=False,window=1,thought_temperature=.6,action_temperature=.6,thought_presence=0.,action_presence=0.,feedback_mode='typed',action_mode='base'))
  q.pop('skills509',None);q.pop('deadline_epoch',None)
  jobs.append(dict(role='skills_sentry',spec=str(folder/'job.json'),job=q))
 reg=read(A/'qwen36_completion_round516_20261105/registration.json')
 for x in reg['jobs']:
  q=read(Path(x['folder'])/'job.json');jobs.append(dict(role='auto_base' if 'base_full' in q['id'] else 'auto_method',spec=str(Path(q['folder'])/'job.json'),job=q))
 auto=copy.deepcopy(next(x['job'] for x in jobs if x['role']=='auto_method'));folder=D/'jobs/automation_sentry';folder.mkdir(parents=True,exist_ok=True)
 prior=read(A/'experiment_completion_round480_20261101/jobs/qwen35_automationbench_sentry_author_s111/job.json')
 for k in ('policy','actor_temperature','total_output_budget','progress_profile'):auto[k]=prior[k]
 auto.update(id='qwen36_automationbench_sentry_author_full_s111',folder=str(folder),tasks=list(auto['seed_tasks']),concurrency=1,environment_preparation_limit=1,sentry_playbook_path=str(folder/'playbook.json'),automation468=None,calibration509=False,feedback511=False,recovery518=False,dispatch_chunk=64,reply_token_cap=65536,completion_backfill526=True)
 auto.pop('deadline_epoch',None)
 jobs.append(dict(role='auto_sentry',spec=str(folder/'job.json'),job=auto))
 for x in jobs:
  f=Path(x['job']['folder']);f.mkdir(parents=True,exist_ok=True)
  if not Path(x['spec']).exists():write(Path(x['spec']),x['job'])
 write(D/'registration.json',dict(at=time.time(),jobs=jobs,protocol='User requests full Qwen3.6 without pilot promotion gates. Fixed mild_feedback configuration evaluated on all81; preserve existing pilot results and active pilot workers. Existing Automation Base/main600 continue. New same-model Sentry Skills81 in two independent serial streams and Automation600 serial; fresh isolated playbooks. Original task budgets and policy-specific author sampling retained. All Qwen3.6 physical calls share existing12 slots. No valid zero retries or taskwise candidate selection.'))
 return jobs
def compare(v,c):
 names=v.keys()&c.keys()
 return dict(n=len(names),method=sum(v[t] for t in names)/len(names),control=sum(c[t] for t in names)/len(names)) if names else dict(n=0)
def main():
 D.mkdir(exist_ok=True)
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);jobs=register();children={};retry={}
  env=dict(os.environ,PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL',PYTHONUNBUFFERED='1')
  for k in list(env):
   if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
  base={}
  for line in (R/'paper/feedback_conditioned_sampling/data/task_results.jsonl').open():
   r=json.loads(line)
   if r['model']=='qwen36' and r['benchmark']=='SkillsBench' and r['method']=='Base':base[r['task']]=r['score']
  while True:
   report=[];groups={}
   for x in jobs:
    j=x['job'];f=Path(j['folder']);v=values(j);groups.setdefault(x['role'],{}).update(v);key=j['id'];p=children.get(key)
    if p is not None and p.poll() is not None:p.wait();del children[key];retry[key]=time.time()+60
    external=held(f);live=key in children or external
    if len(v)<len(j['tasks']) and not live and time.time()>=retry.get(key,0):
     with socket.socket() as sock:sock.bind(('0.0.0.0',0));j['port']=sock.getsockname()[1]
     write(Path(x['spec']),j)
     runner='run_automation_budget_round525.py' if j['benchmark']=='automationbench' and x['role']=='auto_sentry' else 'run_experiment_job_round509.py'
     with (f/'full528.log').open('a') as log:p=subprocess.Popen([str(P),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'full528_supervisor.json'),'--',str(P),str(R/'scripts'/runner),'--job',x['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
     children[key]=p;live=True
    report.append(dict(id=key,role=x['role'],completed=len(v),planned=len(j['tasks']),running=live,external=external))
   result=dict(at=time.time(),jobs=report,skills=dict(method=len(groups.get('skills_method',{})),sentry=len(groups.get('skills_sentry',{})),vs_base=compare(groups.get('skills_method',{}),base),vs_sentry=compare(groups.get('skills_method',{}),groups.get('skills_sentry',{}))),automation=dict(method=len(groups.get('auto_method',{})),base=len(groups.get('auto_base',{})),sentry=len(groups.get('auto_sentry',{})),vs_base=compare(groups.get('auto_method',{}),groups.get('auto_base',{})),vs_sentry=compare(groups.get('auto_method',{}),groups.get('auto_sentry',{}))))
   write(D/'status.json',result)
   if all(x['completed']==x['planned'] for x in report) and not children:write(D/'terminal.json',result);break
   time.sleep(30)
if __name__=='__main__':main()
