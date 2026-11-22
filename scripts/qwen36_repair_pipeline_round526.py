"""Validate the recovery-window fix, then confirm a fixed candidate before full81."""
import copy,fcntl,json,os,socket,subprocess,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'qwen36_finish_repair_round526_20261106/repair_pipeline';PY=A/'clawarena_team_env_round305/bin/python';B=A/'exploration_window_round509_20261103/jobs'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp526');t.write_text(json.dumps(x,indent=2));t.replace(p)
def vals(f):return {r['task']:r['reward'] for r in read(f/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None}
def held(f):
 with (f/'coordinator.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);return False
  except BlockingIOError:return True
def main():
 D.mkdir(exist_ok=True);baseline={};old={}
 for line in (R/'paper/feedback_conditioned_sampling/data/task_results.jsonl').open():
  x=json.loads(line)
  if x['model']=='qwen36' and x['benchmark']=='SkillsBench' and x['method'] in ('Base','FCD'):(baseline if x['method']=='Base' else old)[x['task']]=x['score']
 # Two hypotheses registered before new outcomes; the third uses the model's
 # local generation_config temperature and runs only if neither initial pilot wins.
 template=read(B/'qwen36_skillsbench_coupled_recovery_pilot_s111/job.json');prior=read(A/'fifteen_hour_queue_round525_20261105/jobs/qwen36_skills_action035_pilot_s111/job.json')
 configs={'window_fix':dict(prior['skills509']),'mild_feedback':dict(template['skills509'],thought_anchor=.6,action_anchor=.6,delta=.2,presence=.1,window=1,precision=.3,action_cooling=.1),'native_thought':dict(template['skills509'],thought_anchor=1.,action_anchor=.6,delta=.2,presence=.1,window=1,precision=.3,action_cooling=.1)}
 configs['window_fix']['window']=1
 jobs={}
 for variant,config in configs.items():
  for phase in ('pilot','confirmation','remaining'):
   j=copy.deepcopy(template);j.update(id=f'qwen36_{variant}_{phase}_s111',folder=str(D/'jobs'/f'{variant}_{phase}'),tasks=read(B/f'qwen36_skillsbench_coupled_recovery_{phase}_s111/job.json')['tasks'],concurrency=4,environment_preparation_limit=4,skills509=config)
   j['progress_profile']['window']=1;j['environment_image']='imgc-0ab5tdsjesr71dh6e';f=Path(j['folder']);f.mkdir(parents=True,exist_ok=True)
   if not (f/'job.json').exists():write(f/'job.json',j)
   jobs[(variant,phase)]=j
 write(D/'registration.json',dict(at=time.time(),configs=configs,jobs=list(jobs.values()),protocol='User reprioritized Qwen3.6 repair immediately; unrelated Automation and other models continue. Fix ignored recovery window; fixed24 pilot, disjoint24 confirmation, remaining33 only after candidate exceeds same-task Base and frozen FCD. Same model, seed111, canonical81 seed map, official task budgets and physical slot directory. No taskwise best selection or retries of valid zero rewards.'))
 env=dict(os.environ,PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL',PYTHONUNBUFFERED='1')
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 def prerequisites():
  original=sum(len(vals(B/f'qwen36_skillsbench_coupled_recovery_{p}_s111')) for p in ('pilot','confirmation','remaining'))
  reg=read(A/'fifteen_hour_queue_round525_20261105/registration.json');full=[j for j in reg['jobs'] if j['benchmark']=='automationbench' and j['id'].endswith('_full')]
  sentry=sum(len(vals(Path(j['folder']))) for j in reg['jobs'] if j.get('serial_sentry'))
  auto_main=next(j for j in read(A/'qwen36_completion_round516_20261105/registration.json')['jobs'] if 'main_full' in j['id'])
  formal=read(D.parent/'formal_skills_results.json').get('reports',{})
  return dict(skills=81 if formal.get('qwen36',{}).get('statistical_complete') else original,raw_skills=original,auto_full={j['id']:len(outcomes(Path(j['folder']))) for j in full},sentry=81 if formal.get('qwen35_sentry',{}).get('statistical_complete') else sentry,raw_sentry=sentry,qwen36_auto_main=len(outcomes(Path(auto_main['folder']))))
 with (D/'pipeline.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   p=prerequisites();write(D/'status.json',dict(at=time.time(),stage='finish_existing_runs_first',prerequisites=p))
   if p['skills']==81:break
   time.sleep(60)
  children={};retry={};starts={};active=[('window_fix','pilot'),('mild_feedback','pilot')];winner=None;third=False;stage='pilot'
  while True:
   report=[]
   for key in active:
    j=jobs[key];f=Path(j['folder']);v=vals(f);p=children.get(key)
    if p is not None and p.poll() is not None:p.wait();del children[key];retry[key]=time.time()+60
    live=key in children or held(f)
    if len(v)<len(j['tasks']) and not live and time.time()>=retry.get(key,0):
     with socket.socket() as sock:sock.bind(('0.0.0.0',0));j['port']=sock.getsockname()[1]
     write(f/'job.json',j)
     with (f/'repair526.log').open('a') as log:p=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'repair526_supervisor.json'),'--',str(PY),str(R/'scripts/run_experiment_job_round509.py'),'--job',str(f/'job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
     children[key]=p;starts[key]=starts.get(key,0)+1;live=True
    names=set(v);report.append(dict(variant=key[0],phase=key[1],completed=len(v),planned=len(j['tasks']),mean=sum(v.values())/len(v) if v else None,base=sum(baseline[t] for t in names)/len(names) if names else None,frozen_fcd=sum(old[t] for t in names)/len(names) if names else None,running=live))
   write(D/'status.json',dict(at=time.time(),stage=stage,winner=winner,jobs=report))
   complete=all(r['completed']==r['planned'] for r in report) and not children
   if complete:
    if stage=='pilot':
     eligible=[r for r in report if r['mean']>r['base'] and r['mean']>r['frozen_fcd']]
     if not eligible and not third:active.append(('native_thought','pilot'));third=True
     elif not eligible:write(D/'terminal.json',dict(at=time.time(),result='No candidate above same-task Base; retain existing full results',jobs=report));break
     else:winner=max(eligible,key=lambda r:r['mean'])['variant'];active=[(winner,'confirmation')];stage='confirmation'
    elif stage=='confirmation':
     r=report[0]
     if r['mean']>r['base'] and r['mean']>r['frozen_fcd']:active=[(winner,'remaining')];stage='full_completion'
     else:write(D/'terminal.json',dict(at=time.time(),result='Independent confirmation did not beat controls',jobs=report,winner=winner));break
    else:
     combined={}
     for phase in ('pilot','confirmation','remaining'):combined.update(vals(Path(jobs[(winner,phase)]['folder'])))
     write(D/'terminal.json',dict(at=time.time(),result='full81_completed',winner=winner,n=len(combined),mean=sum(combined.values())/len(combined),scores=combined));break
   time.sleep(20)
if __name__=='__main__':main()
