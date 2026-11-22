"""Keep the registered queue alive, resolve observed port collisions, refresh full results."""
import fcntl,json,os,signal,socket,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/exploration_window_round509_20261103';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def live(state):
 s=read(state);pid=s.get('supervisor_pid');p=Path(f'/proc/{pid}/cmdline');stat=Path(f'/proc/{pid}/stat')
 return bool(pid and p.exists() and str(state).encode() in p.read_bytes().split(b'\0') and stat.exists() and stat.read_text().rsplit(')',1)[1].split()[0]!='Z' and s.get('exit_code') is None)
def main():
 reg=read(D/'registration.json');children=[];env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL');last_refresh=0;fixes={}
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 with (D/'watch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while time.time()<reg['deadline_epoch']:
   now=time.time()
   if not live(D/'queue_supervisor.json'):
    with (D/'queue.log').open('a') as log:
     p=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(D/'queue_supervisor.json'),'--',str(PY),str(R/'scripts/queue_exploration_window_round509.py')],env=env,cwd=R,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True);children.append(p)
   for j in reg['jobs']:
    f=Path(j['folder']);log=f/'gateway.log'
    if not log.exists():continue
    tail=log.read_text(errors='replace')[-1500:]
    if 'address already in use' not in tail:continue
    stamp=log.stat().st_mtime
    if fixes.get(j['id'])==stamp:continue
    with (f/'coordinator.lock').open('a') as check:
     try:fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:continue
     spec=read(Path(j['spec']))
     with socket.socket() as sock:sock.bind(('0.0.0.0',0));spec['port']=sock.getsockname()[1]
     Path(j['spec']).write_text(json.dumps(spec,indent=2));fixes[j['id']]=stamp
   if now-last_refresh>=3600 and not any(p.poll() is None for p in children if getattr(p,'is_refresh',False)):
    with (D/'paper_refresh.log').open('a') as log:
     p=subprocess.Popen(['/usr/bin/python3',str(R/'scripts/refresh_paper_window_round501.py')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log);p.is_refresh=True;children.append(p)
    last_refresh=now
   for p in children:
    if p.poll() is not None:p.wait()
   (D/'watch_status.json').write_text(json.dumps(dict(at=now,deadline_epoch=reg['deadline_epoch'],queue_live=live(D/'queue_supervisor.json'),port_fixes=list(fixes),last_paper_refresh_start=last_refresh),indent=2))
   time.sleep(45)
  state=D/'queue_supervisor.json';s=read(state)
  if live(state):os.kill(s['supervisor_pid'],signal.SIGTERM)
  for p in children:
   if p.poll() is not None:p.wait()
  (D/'watch_terminal.json').write_text(json.dumps(dict(at=time.time(),deadline_reached=True,model_services_preserved=True)))
if __name__=='__main__':main()
