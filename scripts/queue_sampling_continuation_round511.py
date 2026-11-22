"""Continue registered feedback candidates on identity-verified new model capacity."""
import concurrent.futures,fcntl,json,os,signal,socket,subprocess,time
from pathlib import Path
import httpx
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'sampling_continuation_round511_20261105';PY=A/'clawarena_team_env_round305/bin/python'
def read(p):return json.loads(Path(p).read_text()) if Path(p).exists() else {}
def write(p,v):
 t=p.with_name(p.name+'.tmp511');t.write_text(json.dumps(v,indent=2));t.replace(p)
def scores(j):
 f=Path(j['folder'])
 if j['benchmark']=='automationbench':return {k:v['score'] for k,v in outcomes(f).items()}
 return {r['task']:float(r['reward']) for r in read(f/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None}
def held(f):
 with (f/'coordinator.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);return False
  except BlockingIOError:return True
def probe(host):
 for port in (18600,8000,18610):
  e=f'http://{host}:{port}'
  try:
   with httpx.Client(trust_env=False,timeout=3) as client:
    info=client.get(e+'/get_model_info');info.raise_for_status();path=info.json().get('model_path','');health=client.get(e+'/health').status_code
    if health==200 and any(n in path for n in ('Qwen3.5-35B-A3B','Qwen3.6-35B-A3B')):return dict(host=host,endpoint=e,model_path=path,tag='qwen35' if 'Qwen3.5-' in path else 'qwen36',ready=True)
    if path:return dict(host=host,endpoint=e,model_path=path,ready=False,health=health)
  except (httpx.HTTPError,ValueError):pass
 return dict(host=host,ready=False)
def paired(j,v,controls):
 result={}
 for label,c in controls.get(j['tag'],{}).get(j['benchmark'],{}).items():
  if label not in ('Base','FCD','Sentry') and not (j['tag']=='qwen35' and j['benchmark']=='skillsbench'):continue
  ts=set(j['tasks'])&set(v)&set(c);n=len(ts)
  result[label]=dict(n=n,mean=sum(v[t] for t in ts)/n if n else None,control_mean=sum(c[t] for t in ts)/n if n else None,delta=sum(v[t]-c[t] for t in ts)/n if n else None,full=sum(v[t]>=1-1e-9 for t in ts),control_full=sum(c[t]>=1-1e-9 for t in ts))
 return result
def qualified(j,v,controls):
 p=paired(j,v,controls);needed=[x for label,x in p.items() if label!='Sentry']
 return bool(needed) and len(v)==j['planned'] and all(x['n']==j['planned'] and x['delta']>0 and x['full']>=x['control_full'] for x in needed)
def reuse_workers(j):
 if j['benchmark']!='skillsbench':return 0
 f=Path(j['folder']);prev=f/'fresh_worker_origin'
 if (f/'manifest.json').exists() or (prev/'retry_controller_round315.json').exists():return 0
 from power_agent.skills_vm_pool_round376 import locked
 registry=read(A/'exploration_window_round509_20261103/registration.json');donors=[]
 for old in registry['jobs']:
  if old['benchmark']!='skillsbench':continue
  source=Path(old['folder']);rows=read(source/'manifest.json').get('rows',[])
  if not rows or not all(r.get('valid') for r in rows) or held(source):continue
  for name,w in read(source/'retry_controller_round315.json').get('workers',{}).items():
   config=source/'private'/(name+'.json')
   if w.get('phase')=='finished' and w.get('session_id') and config.exists():donors.append((source,w['session_id'],config))
 workers={};(prev/'private').mkdir(parents=True,exist_ok=True)
 with locked() as pool:
  for source,sid,config in donors:
   if len(workers)>=4:break
   owner=pool['sessions'].get(sid,{}).get('owner')
   if owner not in (None,str(source),'primary-pool'):continue
   name='thought05-'+str(len(workers));pool['sessions'][sid]=dict(source=str(source),owner=str(f));workers[name]=dict(session_id=sid)
   p=prev/'private'/(name+'.json');p.write_text(config.read_text());p.chmod(0o600)
 write(prev/'retry_controller_round315.json',dict(workers=workers));return len(workers)
def main():
 reg=read(D/'registration.json');jobs=reg['jobs'];children={};assigned={};starts={};empty_starts={};launched_n={};retry_at={};smoked=set();controls={};smokes={}
 env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RESEARCH_BACKGROUND_JOB='1',AGENTBAY_LOG_LEVEL='CRITICAL')
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 def busy(j):return j['id'] in children and children[j['id']].poll() is None or held(Path(j['folder']))
 def launch(j,endpoint,v):
  key=j['id'];f=Path(j['folder'])
  if busy(j) or time.time()<retry_at.get(key,0) or empty_starts.get(key,0)>=3:return False
  spec=read(j['spec']);spec.update(endpoint=endpoint,endpoints=[endpoint],slot_directory=str(D/('slots_'+endpoint.split('//')[-1].replace(':','_'))),concurrency=4)
  with socket.socket() as stream:stream.bind(('0.0.0.0',0));spec['port']=stream.getsockname()[1]
  reused=reuse_workers(j);write(Path(j['spec']),spec)
  with (f/'continuation511.log').open('a') as log:
   p=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'continuation511_supervisor.json'),'--',str(PY),str(R/'scripts'/j['runner']),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
  children[key]=p;assigned[key]=endpoint;starts[key]=starts.get(key,0)+1;launched_n[key]=len(v);retry_at[key]=time.time()+180
  with (D/'launches.jsonl').open('a') as out:out.write(json.dumps(dict(at=time.time(),id=key,endpoint=endpoint,reused_workers=reused,supervisor=p.pid))+'\n')
  return True
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while time.time()<reg['deadline_epoch']:
   values={j['id']:scores(j) for j in jobs}
   for j in jobs:
    key=j['id'];p=children.get(key)
    if p is not None and p.poll() is not None:
     p.wait();empty_starts[key]=empty_starts.get(key,0)+1 if len(values[key])==launched_n.get(key) else 0;del children[key]
   controls={tag:{'skillsbench':{},'automationbench':{}} for tag in reg['models']}
   for line in (R/'paper/feedback_conditioned_sampling/data/task_results.jsonl').open():
    x=json.loads(line);bench={'SkillsBench':'skillsbench','AutomationBench':'automationbench'}.get(x['benchmark'])
    if bench and x['model'] in controls:controls[x['model']][bench].setdefault(x['method'],{})[x['task']]=x['score']
   with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:hosts=list(pool.map(probe,reg['new_hosts']))
   write(D/'new_hosts.json',dict(at=time.time(),hosts=hosts))
   for host in hosts:
    if not host['ready'] or host['endpoint'] in smoked:continue
    try:
     with httpx.Client(trust_env=False,timeout=45) as client:
      response=client.post(host['endpoint']+'/generate',json=dict(text='<|im_start|>user\nReply OK.<|im_end|>\n<|im_start|>assistant\n',sampling_params=dict(max_new_tokens=8,temperature=0)));response.raise_for_status()
     smoked.add(host['endpoint']);smokes[host['endpoint']]=dict(at=time.time(),model_path=host['model_path'],status=200)
     write(D/'host_smokes.json',smokes)
    except httpx.HTTPError:host['ready']=False
   resources=[dict(tag='glm',endpoint=reg['models']['glm']['endpoints'][0],auto_limit=1,skills_limit=1),dict(tag='qwen36',endpoint=reg['models']['qwen36']['endpoints'][0],auto_limit=0,skills_limit=1)]
   resources += [dict(tag=h['tag'],endpoint=h['endpoint'],auto_limit=2,skills_limit=1) for h in hosts if h['ready'] and h['endpoint'] in smoked]
   decisions=[]
   for resource in resources:
    for bench,limit in [('automationbench',resource['auto_limit']),('skillsbench',resource['skills_limit'])]:
     if not limit:continue
     group=[j for j in jobs if j['tag']==resource['tag'] and j['benchmark']==bench]
     active=[j for j in group if busy(j) and assigned.get(j['id'])==resource['endpoint']];available=max(0,limit-len(active));eligible=[]
     for pilot in [j for j in group if j['phase']=='pilot']:
      if len(values[pilot['id']])<pilot['planned']:
       if not busy(pilot):eligible.append(pilot)
       continue
      if qualified(pilot,values[pilot['id']],controls):
       conf=next(j for j in group if j['variant']==pilot['variant'] and j['phase']=='confirmation')
       if len(values[conf['id']])<conf['planned']:
        if not busy(conf):eligible.insert(0,conf)
       elif qualified(conf,values[conf['id']],controls):
        rem=next(j for j in group if j['variant']==pilot['variant'] and j['phase']=='remaining')
        if len(values[rem['id']])<rem['planned'] and not busy(rem):eligible.insert(0,rem)
     admitted=[]
     for j in eligible:
      if len(admitted)>=available:break
      if launch(j,resource['endpoint'],values[j['id']]):admitted.append(j['id'])
     decisions.append(dict(endpoint=resource['endpoint'],benchmark=bench,admitted=admitted,active=[j['id'] for j in active]))
   rows=[]
   for j in jobs:
    v=values[j['id']]
    if not v and not busy(j) and not starts.get(j['id']):continue
    rows.append(dict(id=j['id'],tag=j['tag'],benchmark=j['benchmark'],phase=j['phase'],completed=len(v),planned=j['planned'],mean=sum(v.values())/len(v) if v else None,fully_correct=sum(x>=1-1e-9 for x in v.values()),running=busy(j),endpoint=assigned.get(j['id']),starts=starts.get(j['id'],0),empty_starts=empty_starts.get(j['id'],0),comparisons=paired(j,v,controls)))
   write(D/'status.json',dict(at=time.time(),deadline_epoch=reg['deadline_epoch'],new_hosts=hosts,decisions=decisions,jobs=rows))
   time.sleep(30)
  for p in children.values():
   if p.poll() is None:p.send_signal(signal.SIGTERM)
  for p in children.values():p.wait()
  write(D/'terminal.json',dict(at=time.time(),deadline_reached=True,model_services_preserved=True))
if __name__=='__main__':main()
