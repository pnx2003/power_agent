"""Complete promising Auto confirmations and pending GLM pilots using spare capacity."""
import fcntl,json,os,signal,socket,subprocess,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'original_anchor_recovery_round518_20261105';PY=A/'clawarena_team_env_round305/bin/python';ENDPOINTS=['http://109.22.128.141:18600','http://109.22.128.168:18600','http://109.22.128.147:18600']
def read(p):return json.loads(Path(p).read_text()) if Path(p).exists() else {}
def write(p,v):
 t=p.with_name(p.name+'.tmp518');t.write_text(json.dumps(v,indent=2));t.replace(p)
def held(f):
 with (f/'coordinator.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);return False
  except BlockingIOError:return True
def prepare():return read(D/'registration.json')
def values(j):
 f=Path(j['folder'])
 if j['benchmark']=='automationbench':return {k:v['score'] for k,v in outcomes(f).items()}
 return {r['task']:r['reward'] for r in read(f/'manifest.json').get('rows',[]) if r.get('valid')}
def main():
 reg=prepare();children={};starts={};empty={};before={};retry={};env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',AGENTBAY_LOG_LEVEL='CRITICAL')
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   vs={j['id']:values(j) for j in reg['jobs']};rows=[]
   for j in reg['jobs']:
    key=j['id'];f=Path(j['folder']);n=len(vs[key]);p=children.get(key)
    if p is not None and p.poll() is not None:
     p.wait();empty[key]=empty.get(key,0)+1 if n==before[key] else 0;del children[key]
    live=key in children or held(f)
    if n<j['planned'] and not live and time.time()>=retry.get(key,0) and empty.get(key,0)<3:
     glm_auto=sum(x['id'] in children for x in reg['jobs'] if x['tag']=='glm' and x['benchmark']=='automationbench')
     if j['tag']!='glm' or j['benchmark']!='automationbench' or glm_auto<2:
      spec=read(j['spec'])
      with socket.socket() as sock:sock.bind(('0.0.0.0',0));spec['port']=sock.getsockname()[1]
      write(Path(j['spec']),spec)
      with (f/'recovery518.log').open('a') as log:p=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'recovery518_supervisor.json'),'--',str(PY),str(R/'scripts'/j['runner']),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
      children[key]=p;starts[key]=starts.get(key,0)+1;before[key]=n;retry[key]=time.time()+120;live=True
    rows.append(dict(id=key,tag=j['tag'],benchmark=j['benchmark'],completed=n,planned=j['planned'],mean=sum(vs[key].values())/n if n else None,running=live,starts=starts.get(key,0),empty_restarts=empty.get(key,0)))
   write(D/'status.json',dict(at=time.time(),jobs=rows,skills_qwen_primary=True))
   if all(x['completed']>=x['planned'] or x['empty_restarts']>=3 for x in rows) and not children:break
   time.sleep(20)
  for p in children.values():p.wait()
  write(D/'terminal.json',dict(at=time.time(),jobs=rows,model_services_preserved=True))
if __name__=='__main__':main()
