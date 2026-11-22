"""Keep full evaluation cohorts supplied for fifteen hours; preserve valid trials."""
import concurrent.futures,copy,fcntl,json,os,socket,subprocess,sys,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));D=R/'artifacts/fifteen_hour_six_nodes_round540_20261106';A=R/'artifacts';P=A/'clawarena_team_env_round305/bin/python'
from scripts.assess_automation_tuning_round493 import outcomes
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp540');tmp.write_text(json.dumps(d,indent=2));tmp.replace(p)
def prepare():
 if (D/'registration.json').exists():return read(D/'registration.json')
 D.mkdir(exist_ok=True);start=time.time();end=start+15*3600;jobs=[]
 template=read(A/'experiment_completion_round480_20261101/jobs/qwen35_automationbench_auto_typed_balanced_p2468_no_loop_s111/job.json')
 endpoints=read(A/'full_six_nodes_round538_20261106/protocol.json')['deepswe_jobs'][0]['endpoints']
 q36=read(A/'qwen36_full_sentry_round528_20261106/registration.json')['jobs']
 for seed in (222,333,444):
  for arm in ('base','main','no_loop','no_error','no_adaptive'):
   j=copy.deepcopy(template);j['policy']='fixed_base' if arm=='base' else 'auto_typed_balanced_p2468'+('' if arm=='main' else '_'+arm)
   j['automation468'].update(errors=arm!='no_error',loops=arm!='no_loop',adaptive=arm!='no_adaptive')
   if arm=='base':j.pop('automation468',None)
   j.update(tag='qwen35',endpoints=endpoints,served_model='Qwen/Qwen3.5-35B-A3B',concurrency=12,endpoint_caps538={e:(10 if '128.141:' in e else 11) for e in endpoints})
   add(j,arm,seed,end,jobs)
  for role,arm in [('auto_base','base'),('auto_method','main')]:
   j=read(Path(next(x['spec'] for x in q36 if x['role']==role)))
   j.update(endpoints=['http://109.22.117.207:18610'],concurrency=6,endpoint_caps538={'http://109.22.117.207:18610':11})
   add(j,arm,seed,end,jobs)
 reg=dict(at=start,deadline_epoch=end,hours=15,jobs=jobs,primary=['DeepSWE full565','SaaSBench full530','existing Qwen3.6 and audio evaluations'],protocol='Full600-task AutomationBench replications, fixed seeds222/333/444. Original frozen Base/main/three ablations, same50-turn65536-token budgets. No score-based promotion or retry. Spare requests share the exact new-benchmark physical slot locks; reserve one slot per remote node for new benchmark requests and two on141 for original work. Do not restart model services. At fifteen hours stop new chunks and let active chunks complete.')
 write(D/'registration.json',reg);return reg
def add(j,arm,seed,end,jobs):
 name=f"{j['tag']}_automationbench_{arm}_s{seed}";f=D/'jobs'/name;f.mkdir(parents=True,exist_ok=True)
 j.update(id=name,folder=str(f),seed=seed,seed_tasks=list(j.get('seed_tasks',j['tasks'])),tasks=list(j.get('seed_tasks',j['tasks'])),port=0,reused={},deadline_epoch=end,dispatch_chunk=24,max_steps=50,reply_token_cap=65536,spare_capacity540=True,spare_load_ceiling540=11,slot_directory=str(A/'new_benchmarks_round537_20261106/request_slots'))
 j.pop('completion_backfill526',None);j.pop('wait_for_skills_round480',None)
 write(f/'job.json',j);jobs.append(dict(id=name,tag=j['tag'],arm=arm,seed=seed,folder=str(f),planned=len(j['tasks']),spec=str(f/'job.json')))
def alive(state):
 d=read(state);pid=d.get('supervisor_pid');p=Path('/proc')/str(pid)/'cmdline'
 return bool(pid and p.exists() and str(state).encode() in p.read_bytes())
def launch(script,state,log,env,args=()):
 with log.open('ab') as out:
  return subprocess.Popen([str(P),str(R/'scripts/process_supervisor_round457.py'),'--state',str(state),'--',str(P),str(R/'scripts'/script),*args],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=out,start_new_session=True)
def loads():
 import httpx
 eps=['http://109.22.117.207:18610']+['http://109.22.128.'+x+':18600' for x in ['153','155','140','154','141']]
 def one(e):
  try:
   rows=httpx.get(e+'/get_load',trust_env=False,timeout=5).json();return e,dict(running=sum(x.get('running_details',{}).get('num_reqs',x.get('num_reqs',0)) for x in rows),waiting=sum(x.get('num_waiting_reqs',0) or 0 for x in rows))
  except Exception:return e,dict(error='probe_failed')
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:return dict(pool.map(one,eps))
def main():
 for k in list(os.environ):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
 reg=prepare();env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='2',AGENTBAY_LOG_LEVEL='CRITICAL',LITELLM_LOCAL_MODEL_COST_MAP='True')
 children={};retry={};starts={};background={};last={};no_progress={}
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while time.time()<reg['deadline_epoch']:
   current_loads=loads();rows=[];seen_groups=set()
   for j in reg['jobs']:
    f=Path(j['folder']);n=len(outcomes(f));key=j['id'];p=children.get(key)
    if p is not None and p.poll() is not None:
     p.wait();children.pop(key);no_progress[key]=no_progress.get(key,0)+1 if n==last.get(key) else 0;retry[key]=time.time()+(180 if no_progress[key] else 0)
    if n>=j['planned']:continue
    group=(j['tag'],j['arm'])
    if group in seen_groups:continue
    seen_groups.add(group)
    local_load=current_loads.get('http://109.22.117.207:18610',{}).get('running',12)
    if key not in children and time.time()>=retry.get(key,0) and (j['tag']!='qwen36' or local_load<=8):
     spec=read(Path(j['spec']))
     with socket.socket() as sock:sock.bind(('0.0.0.0',0));spec['port']=sock.getsockname()[1]
     write(Path(j['spec']),spec)
     children[key]=launch('run_spare_full_round540.py',f/'supervisor.json',f/'queue.log',env,('--job',j['spec']))
     starts[key]=starts.get(key,0)+1;last[key]=n
     if j['tag']=='qwen36':current_loads['http://109.22.117.207:18610']['running']=12
    rows.append(dict(id=key,completed=n,planned=j['planned'],running=key in children,starts=starts.get(key,0),empty_chunks=no_progress.get(key,0)))
   # Recover dead full controllers and collectors; never interrupt live trials.
   full=A/'full_six_nodes_round538_20261106'
   for name,script in [('saas_queue','queue_saas_agentbay_round538.py'),('result_recovery','recover_saas_results_round539.py')]:
    state=full/(name+'_supervisor.json')
    phase=read(full/(name+'.json')).get('phase')
    if not alive(state) and phase!='complete' and time.time()>=retry.get(name,0):
     background[name]=launch(script,state,full/(name+'.log'),env);retry[name]=time.time()+180
   state=full/'deepswe_queue_supervisor.json'
   if not alive(state) and read(full/'deepswe_queue.json').get('phase')!='complete' and time.time()>=retry.get('deepswe',0):
    dp=R/'.venvs/new_benchmarks_round537/bin/python'
    with (full/'deepswe_queue.log').open('ab') as log:background['deepswe']=subprocess.Popen([str(dp),str(R/'scripts/process_supervisor_round457.py'),'--state',str(state),'--',str(dp),str(R/'scripts/queue_deepswe_round538.py')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    retry['deepswe']=time.time()+180
   for key,p in list(background.items()):
    if p.poll() is not None:p.wait();background.pop(key)
   snapshot=dict(at=time.time(),deadline_epoch=reg['deadline_epoch'],remaining_hours=(reg['deadline_epoch']-time.time())/3600,loads=current_loads,jobs=rows,full_queues={b:read(full/(b+'_queue.json')) for b in ['deepswe','saas']})
   write(D/'status.json',snapshot)
   with (D/'utilization.jsonl').open('a') as out:out.write(json.dumps(dict(at=snapshot['at'],loads=current_loads))+'\n')
   time.sleep(30)
  # Finish active work without the parent subreaper terminating descendants.
  write(D/'window_finished.json',dict(at=time.time(),new_admissions_closed=True,active_chunks=len(children)))
  for p in children.values():p.wait()
  while any(p.poll() is None for p in background.values()):time.sleep(30)
if __name__=='__main__':main()
