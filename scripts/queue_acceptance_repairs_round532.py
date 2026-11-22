"""Run unmet comparisons only, with fixed candidates and complete-task gates."""
import copy,fcntl,json,os,signal,socket,subprocess,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'acceptance_policy_round532_20261106';P=A/'clawarena_team_env_round305/bin/python';B=A/'exploration_window_round509_20261103/jobs'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp532-'+str(os.getpid()));t.write_text(json.dumps(x,indent=2));t.replace(p)
def held(f):
 with (f/'coordinator.lock').open('a') as l:
  try:fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB);return False
  except BlockingIOError:return True
def values(x):
 j=x['job'];f=Path(x['folder'])
 if j['benchmark']=='automationbench':return {t:r['score'] for t,r in outcomes(f).items()}
 if j['benchmark']=='terminalbench':return read(f/'terminal_scores.json').get('scores',{})
 if j['benchmark']=='clawarena_audio':return {r['scenario_id']:r['rounds_passed']/r['rounds_total'] for r in read(f/'report.json').get('scenarios',[]) if r.get('rounds_total')}
 return {r['task']:r['reward'] for r in read(f/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None}
def stop(state):
 s=read(state);pid=s.get('supervisor_pid');p=Path('/proc')/str(pid)/'cmdline'
 if pid and p.exists() and str(state).encode() in p.read_bytes() and b'process_supervisor_round457.py' in p.read_bytes():os.kill(pid,signal.SIGTERM)
def main():
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);jobs=read(D/'registration.json')['jobs'];controls={}
  for line in (R/'paper/feedback_conditioned_sampling/data/task_results.jsonl').open():
   r=json.loads(line);controls.setdefault((r['model'],r['benchmark']),{}).setdefault(r['method'],{})[r['task']]=r['score']
  env=dict(os.environ,PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL',PYTHONUNBUFFERED='1')
  for k in list(env):
   if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
  children={};retry={};promoted=set();decisions={};starts={}
  def checks(x,v):
   model=x['job'].get('tag','qwen35');bench={'skillsbench':'SkillsBench','automationbench':'AutomationBench','clawarena_audio':'ClawAudio'}.get(x['job']['benchmark']);c=controls.get((model,bench),{})
   wanted=['Base'] if model=='qwen36' else [k for k in c if k not in ('GWA','Sentinel')]
   out={}
   for label in wanted:
    n=v.keys()&c[label].keys()
    if n:out[label]=dict(n=len(n),candidate=sum(v[t] for t in n)/len(n),control=sum(c[label][t] for t in n)/len(n))
   return out
  def qualifies(x,v):
   c=checks(x,v);return len(v)==len(x['job']['tasks']) and bool(c) and all(z['n']==len(v) and z['candidate']>z['control'] for z in c.values())
  def append_phase(parent,phase):
   j=copy.deepcopy(parent['job']);model=j['tag'];bench=j['benchmark'];source=read(B/(f'qwen36_skillsbench_coupled_recovery_{phase}_s111' if model=='qwen36' else f'qwen35_automationbench_cool_action04_{phase}_s111')/'job.json');j['tasks']=source['tasks'];j['concurrency']=2 if model=='qwen36' else 3
   f=Path(parent['folder']).with_name(Path(parent['folder']).name+'_'+phase);j.update(id=parent['id']+'_'+phase,folder=str(f));write(f/'job.json',j)
   x=dict(id=j['id'],folder=str(f),spec=str(f/'job.json'),job=j,runner=parent['runner'],role=model+'_'+bench+'_'+phase,parent=parent['id']);jobs.append(x);write(D/'expanded_registration.json',dict(at=time.time(),jobs=jobs));return x
  while True:
   rows=[];budget={'qwen35':0,'qwen36':0};vals={x['id']:values(x) for x in jobs}
   for x in jobs:
    f=Path(x['folder']);model=x['job'].get('tag','qwen35')
    if held(f) or x['id'] in children and children[x['id']].poll() is None:budget[model]+=x['job']['concurrency']
   ordered=sorted(jobs,key=lambda x:0 if x['role']=='q35_tb_sentry_missing' else 1 if x['role']=='q35_audio_full' else 2)
   for x in ordered:
    key=x['id'];j=x['job'];f=Path(x['folder']);v=vals[key];p=children.get(key)
    if p is not None and p.poll() is not None:p.wait();del children[key];retry[key]=time.time()+60
    live=key in children or held(f);model=j.get('tag','qwen35');cap=10 if model=='qwen35' else 4
    cancelled=(f/'stop_experiment_round532.json').exists();needs_attention=x['role']=='q35_tb_sentry_missing' and starts.get(key,0)>=3
    if len(v)<len(j['tasks']) and not cancelled and not needs_attention and not live and budget[model]+j['concurrency']<=cap and time.time()>=retry.get(key,0):
     with socket.socket() as sock:sock.bind(('0.0.0.0',0));j['port']=sock.getsockname()[1]
     write(Path(x['spec']),j)
     with (f/'acceptance532.log').open('a') as log:p=subprocess.Popen([str(P),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'acceptance532_supervisor.json'),'--',str(P),str(R/'scripts'/x['runner']),'--job',x['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
     children[key]=p;starts[key]=starts.get(key,0)+1;budget[model]+=j['concurrency'];live=True
    rows.append(dict(id=key,role=x['role'],completed=len(v),planned=len(j['tasks']),running=live,cancelled=cancelled,needs_attention=needs_attention,comparisons=checks(x,v)))
   for role in ['q36_skills_pilot','q35_auto_pilot']:
    candidates=[x for x in jobs if x['role']==role]
    if role not in promoted and all(len(vals[x['id']])==len(x['job']['tasks']) for x in candidates):
     eligible=[x for x in candidates if qualifies(x,vals[x['id']])];promoted.add(role)
     if eligible:
      winner=max(eligible,key=lambda x:sum(vals[x['id']].values())/len(vals[x['id']]));append_phase(winner,'confirmation');decisions[role]=dict(winner=winner['id'],stage='confirmation')
     else:decisions[role]=dict(stage='none_above_required_controls')
   for x in list(jobs):
    if x['role'].endswith('_confirmation') and x['id'] not in promoted and len(values(x))==len(x['job']['tasks']):
     promoted.add(x['id'])
     if qualifies(x,values(x)):append_phase(x,'remaining');decisions[x['id']]=dict(stage='full_completion')
     else:decisions[x['id']]=dict(stage='confirmation_failed')
   # Stop obsolete comparison monitors only after the original live method work
   # and Qwen3.6 Base have completed; never interrupt these active evaluations.
   old=read(A/'qwen36_full_sentry_round528_20261106/status.json').get('jobs',[])
   if old and all(r['completed']==r['planned'] for r in old if r['role'] in ('skills_method','auto_base','auto_method')):stop(A/'qwen36_full_sentry_round528_20261106/queue_supervisor.json')
   write(D/'status.json',dict(at=time.time(),jobs=rows,decisions=decisions,model_actor_budget=budget))
   time.sleep(30)
if __name__=='__main__':main()
