"""Complete missing original seed111 experiments, with live model identity checks."""
import concurrent.futures,fcntl,json,os,socket,subprocess,sys,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/original_benchmarks_finish_round542_20261107';P=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp542');t.write_text(json.dumps(d,indent=2));t.replace(p)
def missing(row):
 f=Path(row['folder'])
 if row['benchmark']=='terminalbench':done=read(f/'terminal_scores.json').get('scores',{})
 else:done={x['task'] for x in read(f/'manifest.json').get('rows',[]) if x.get('valid')}
 return [x for x in row['missing'] if x not in done]
def held(f):
 with (f/'coordinator.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);return False
  except BlockingIOError:return True
def main():
 for k in list(os.environ):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
 import httpx
 reg=read(D/'registration.json');children={};retry={};starts={};before={};empty={}
 env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='2',AGENTBAY_LOG_LEVEL='CRITICAL')
 candidates={'qwen36':['http://109.22.117.207:18610'],'qwen35':['http://109.22.128.'+x+':18600' for x in ['153','155','140','154','141','168','147']]+['http://109.22.117.207:18600']}
 def identify(item):
  tag,url=item
  try:
   model=httpx.get(url+'/v1/models',trust_env=False,timeout=3).json()['data'][0]['id']
   return tag,url,model=='Qwen/Qwen3.5-35B-A3B' if tag=='qwen35' else model=='Qwen/Qwen3.6-35B-A3B'
  except Exception:return tag,url,False
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   override=read(D/'endpoint_overrides.json')
   for tag,urls in override.items():candidates[tag]=urls
   ready={k:[] for k in candidates}
   with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
    for tag,url,ok in pool.map(identify,[(tag,u) for tag,urls in candidates.items() for u in urls]):
     if ok:ready[tag].append(url)
   live={};rows=[];budget={'qwen35':0,'qwen36':0}
   for j in reg['jobs']:
    key=j['id'];f=Path(j['folder']);pending=missing(j);p=children.get(key)
    if p is not None and p.poll() is not None:
     p.wait();children.pop(key);empty[key]=empty.get(key,0)+1 if len(pending)==before[key] else 0;retry[key]=time.time()+120
    live[key]=key in children or held(f)
    if live[key]:budget[j['tag']]+=read(Path(j['spec'])).get('concurrency',4)
   for j in sorted(reg['jobs'],key=lambda x:(x['tag']!='qwen36',x['benchmark']!='skillsbench')):
    key=j['id'];pending=missing(j);f=Path(j['folder']);spec=read(Path(j['spec']));cap=8 if j['tag']=='qwen35' else 4
    if pending and not live[key] and ready[j['tag']] and time.time()>=retry.get(key,0) and empty.get(key,0)<3 and budget[j['tag']]+spec['concurrency']<=cap:
     spec.update(endpoint=ready[j['tag']][0],endpoints=ready[j['tag']])
     with socket.socket() as sock:sock.bind(('127.0.0.1',0));spec['port']=sock.getsockname()[1]
     write(Path(j['spec']),spec)
     if j['benchmark']=='skillsbench':
      m=read(f/'manifest.json')
      for x in m.get('rows',[]):
       if not x.get('valid'):x.update(phase='queued',error=None,attempt_limit=len(x.get('attempts',[]))+3)
      write(f/'manifest.json',m)
     for marker in ['stop_experiment_round532.json','stop_new_tasks_round433.json']:
      p=f/marker
      if p.exists():p.rename(D/(f.name+'_'+marker+'.previous'))
     with (f/'completion542.log').open('ab') as log:
      child=subprocess.Popen([str(P),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'completion542_supervisor.json'),'--',str(P),str(R/'scripts'/j['runner']),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
     children[key]=child;live[key]=True;starts[key]=starts.get(key,0)+1;before[key]=len(pending);budget[j['tag']]+=spec['concurrency']
    rows.append(dict(id=key,tag=j['tag'],benchmark=j['benchmark'],initial_missing=len(j['missing']),remaining=len(pending),pending=pending,running=live[key],starts=starts.get(key,0),state='complete' if not pending else 'running' if live[key] else 'waiting_for_model' if not ready[j['tag']] else 'needs_attention' if empty.get(key,0)>=3 else 'queued'))
   write(D/'status.json',dict(at=time.time(),models=ready,jobs=rows,remaining=sum(x['remaining'] for x in rows)))
   if not any(x['remaining'] for x in rows):break
   time.sleep(30)
  for p in children.values():p.wait()
if __name__=='__main__':main()
