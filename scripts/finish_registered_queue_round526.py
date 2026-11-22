"""Take over the scheduled window and finish its registered missing tasks."""
import fcntl,json,os,socket,subprocess,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'qwen36_finish_repair_round526_20261106';OLD=A/'fifteen_hour_queue_round525_20261105';PY=A/'clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,v):
 t=p.with_name(p.name+'.tmp526');t.write_text(json.dumps(v,indent=2));t.replace(p)
def values(j):
 f=Path(j['folder'])
 if j['benchmark']=='automationbench':return outcomes(f)
 return {r['task']:r for r in read(f/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None}
def held(f):
 with (f/'coordinator.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);return False
  except BlockingIOError:return True
def main():
 jobs=read(OLD/'registration.json')['jobs']
 for original in read(A/'qwen36_completion_round516_20261105/registration.json').get('jobs',[]):
  spec=read(Path(original['spec']));jobs.append(dict(original,benchmark='automationbench',tag='qwen36',planned=600))
 env=dict(os.environ,PYTHONPATH=str(R),AGENTBAY_LOG_LEVEL='CRITICAL',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 children={};retry={};starts={}
 write(D/'finish_queue_status.json',dict(at=time.time(),phase='waiting_for_existing_window',jobs=[dict(id=j['id'],completed=len(values(j)),planned=j['planned']) for j in jobs]))
 with (OLD/'queue.lock').open('a') as queue_lock:
  fcntl.flock(queue_lock,fcntl.LOCK_EX)
  while True:
   rows=[]
   for j in jobs:
    f=Path(j['folder']);n=len(values(j));p=children.get(j['id'])
    if p is not None and p.poll() is not None:p.wait();del children[j['id']];retry[j['id']]=time.time()+60
    live=j['id'] in children or held(f)
    if n<j['planned'] and not live and time.time()>=retry.get(j['id'],0):
     spec=read(Path(j['spec']));spec.pop('deadline_epoch',None)
     with socket.socket() as sock:sock.bind(('0.0.0.0',0));spec['port']=sock.getsockname()[1]
     if j['benchmark']=='automationbench':spec.update(dispatch_chunk=128,concurrency=8 if j['tag']=='qwen36' else 12)
     write(Path(j['spec']),spec)
     cmd=[str(PY),str(R/'scripts'/j['runner']),'--job',j['spec']]
     if j.get('serial_sentry'):cmd+=['--stream']
     with (f/'finish526.log').open('a') as log:p=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'finish526_supervisor.json'),'--',*cmd],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
     children[j['id']]=p;starts[j['id']]=starts.get(j['id'],0)+1;live=True
    rows.append(dict(id=j['id'],completed=n,planned=j['planned'],running=live,starts=starts.get(j['id'],0)))
   write(D/'finish_queue_status.json',dict(at=time.time(),phase='running',jobs=rows,reason='User asks to finish all tasks, superseding the fifteen-hour admission cutoff. Preserve first valid outcomes.'))
   if all(r['completed']>=r['planned'] for r in rows) and not children:break
   time.sleep(20)
  write(D/'finish_queue_terminal.json',dict(at=time.time(),jobs=rows))
if __name__=='__main__':main()
