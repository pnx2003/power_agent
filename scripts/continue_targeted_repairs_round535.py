"""Confirm near-threshold candidates and test public interface-error typing."""
import copy,fcntl,json,os,socket,subprocess,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'targeted_repairs_round535_20261106';B=A/'exploration_window_round509_20261103/jobs';P=A/'clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp535-'+str(os.getpid()));t.write_text(json.dumps(x,indent=2));t.replace(p)
def held(f):
 with (f/'coordinator.lock').open('a') as l:
  try:fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB);return False
  except BlockingIOError:return True
def scores(f):return {t:r['score'] for t,r in outcomes(f).items()}
def audio_scores(f):
 out={};root=R/'third_party/ClawArena/ClawArena-Team/data/clawarena-team/scenarios'
 for p in sorted((f/'runs').glob('*/*/metadata.json')):
  x=read(p);task=x.get('scenario_id');rounds=x.get('rounds',[])
  if not task or not x.get('finished_at'):continue
  expected=read(root/task/'questions.json')
  if {r['id'] for r in rounds}=={r['id'] for r in expected}:out.setdefault(task,sum(bool(r['passed']) for r in rounds)/len(rounds))
 return out
def main():
 D.mkdir(exist_ok=True)
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  controls={}
  for line in (R/'paper/feedback_conditioned_sampling/data/task_results.jsonl').open():
   x=json.loads(line)
   if x['model']=='qwen35' and x['benchmark']=='AutomationBench' and x['method'] not in ('GWA','Sentinel'):controls.setdefault(x['method'],{})[x['task']]=x['score']
  origin=A/'acceptance_policy_round532_20261106/jobs/qwen35_auto_native_split_support';template=read(origin/'job.json');jobs=[dict(id=template['id'],folder=str(origin),job=template,phase='pilot',external=True)]
  for name,action in [('typed_interface',.6),('typed_interface_action05',.5)]:
   j=copy.deepcopy(template);f=D/'jobs'/name;f.mkdir(parents=True,exist_ok=True);j.update(id='qwen35_auto_'+name,folder=str(f),concurrency=3);j['automation468'].update(typed_interface535=True,action_anchor=action);write(f/'job.json',j);jobs.append(dict(id=j['id'],folder=str(f),job=j,phase='pilot'))
  write(D/'registration.json',dict(at=time.time(),jobs=jobs,protocol='Fixed48 pilots; keep completed native-split pilot outcomes. New opt-in maps only observed No handler for404 to the precision channel inside the controller, without changing model messages. Pilot may proceed to independent48 if above Base/FCD/all ablations; Sentry must be exceeded on combined96 and full600, without requiring every tuning pilot to beat it. Combined96 must exceed all required same-task controls before remaining504. Full600 is the acceptance gate. Completed valid zeros retained; already-qualified model/benchmark pairs untouched.'))
  env=dict(os.environ,PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL',PYTHONUNBUFFERED='1')
  for k in list(env):
   if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
  children={};retry={};stage='pilot';winner=None;phaseparent=None
  def comparisons(v):
   result={}
   for label,c in controls.items():
    names=v.keys()&c.keys()
    if names:result[label]=dict(n=len(names),candidate=sum(v[t] for t in names)/len(names),control=sum(c[t] for t in names)/len(names))
   return result
  def passes(v,pilot=False):
   c=comparisons(v)
   return bool(c) and all(z['n']==len(v) and (True if pilot and k=='Sentry' else z['candidate']>z['control']) for k,z in c.items())
  def append_phase(parent,phase):
   j=copy.deepcopy(parent['job']);j['tasks']=read(B/f'qwen35_automationbench_cool_action04_{phase}_s111/job.json')['tasks'];f=Path(parent['folder']).with_name(Path(parent['folder']).name+'_'+phase);j.update(id=parent['id']+'_'+phase,folder=str(f));write(f/'job.json',j);x=dict(id=j['id'],folder=str(f),job=j,phase=phase);jobs.append(x);write(D/'expanded_registration.json',dict(at=time.time(),jobs=jobs));return x
  while True:
   rows=[]
   for x in list(jobs):
    j=x['job'];f=Path(x['folder']);v=scores(f);key=x['id'];p=children.get(key)
    if p is not None and p.poll() is not None:p.wait();del children[key];retry[key]=time.time()+60
    live=key in children or held(f)
    if len(v)<len(j['tasks']) and not live and not x.get('external') and time.time()>=retry.get(key,0):
     with socket.socket() as sock:sock.bind(('0.0.0.0',0));j['port']=sock.getsockname()[1]
     write(f/'job.json',j)
     with (f/'repair535.log').open('a') as log:p=subprocess.Popen([str(P),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'repair535_supervisor.json'),'--',str(P),str(R/'scripts/run_automation_budget_round525.py'),'--job',str(f/'job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
     children[key]=p;live=True
    rows.append(dict(id=key,phase=x['phase'],completed=len(v),planned=len(j['tasks']),running=live,comparisons=comparisons(v)))
   pilots=[x for x in jobs if x['phase']=='pilot']
   if stage=='pilot' and all(len(scores(Path(x['folder'])))==len(x['job']['tasks']) for x in pilots):
    eligible=[x for x in pilots if passes(scores(Path(x['folder'])),True)]
    if eligible:winner=max(eligible,key=lambda x:sum(scores(Path(x['folder'])).values())/48);phaseparent=append_phase(winner,'confirmation');stage='confirmation'
    else:stage='no_pilot_above_required_controls'
   elif stage=='confirmation' and len(scores(Path(phaseparent['folder'])))==len(phaseparent['job']['tasks']):
    combined={**scores(Path(winner['folder'])),**scores(Path(phaseparent['folder']))}
    if passes(combined):phaseparent=append_phase(winner,'remaining');stage='full_completion'
    else:stage='confirmation_did_not_meet_acceptance'
   elif stage=='full_completion' and len(scores(Path(phaseparent['folder'])))==len(phaseparent['job']['tasks']):stage='full600_completed'
   # Read actual completed scenario metadata; report.json is produced only at batch end.
   audio={}
   for name in ['qwen35_claw_audio_consecutive2','qwen35_claw_audio_consecutive3']:
    f=A/'acceptance_policy_round532_20261106/jobs'/name;v=audio_scores(f);audio[name]=dict(completed=len(v),planned=21,mean=sum(v.values())/len(v) if v else None,scores=v)
   write(D/'status.json',dict(at=time.time(),stage=stage,winner=winner['id'] if winner else None,jobs=rows,audio=audio))
   time.sleep(30)
if __name__=='__main__':main()
