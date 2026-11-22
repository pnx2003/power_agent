"""Repair only urgent Skills workers' broken download links; retain live task/model channels."""
import concurrent.futures,fcntl,json,os,signal,socket,subprocess,threading,time
from pathlib import Path
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
from power_agent.agentbay_key_pool_round395 import install,PRIVATE
install()
from agentbay import AgentBay
from loguru import logger
logger.remove()
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'qwen36_legacy_skills_round522_20261105';B=D/'jobs';PY=A/'clawarena_team_env_round305/bin/python';CHILDREN=[];LOCK=threading.Lock();KEY=json.loads(PRIVATE.read_text())['keys'][0]
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def command(session,cmd,seconds=15):
 r=session.command.run(cmd,timeout_ms=seconds*1000)
 if not r.success:raise RuntimeError('Worker command failed')
 return r.output
PROBE="curl --head --fail --silent --max-time 5 --proxy http://127.0.0.1:18831 http://skillsbench-runtime.local/verifier-tools.tar.gz -o /dev/null; echo $?"
def repair(target):
 f,name,sid=target;result=dict(worker=name,session_id=sid,folder=str(f),at=time.time())
 try:
  session=AgentBay(api_key=KEY).get(sid).session
  if command(session,PROBE).strip().endswith('0'):return dict(result,phase='healthy')
  # The recorded worker is still preparing. Do not touch the model relay or task containers.
  state=read(f/'retry_controller_round315.json').get('workers',{}).get(name,{})
  if state.get('phase') not in ('installing','running','ready') or state.get('session_id')!=sid:return dict(result,phase='worker_advanced')
  link=session.get_link(protocol_type='https',port=18830)
  if not link.success:return dict(result,phase='link_unavailable')
  stopped=[]
  for p in Path('/proc').glob('[0-9]*/cmdline'):
   try:args=p.read_bytes().split(b'\0')
   except OSError:continue
   if args and args[0].endswith(b'/chisel') and b'client' in args and any(sid.encode() in x for x in args) and any(x.startswith(b'R:0.0.0.0:18831:') for x in args):
    try:os.kill(int(p.parent.name),signal.SIGTERM);stopped.append(int(p.parent.name))
    except ProcessLookupError:pass
  private=read(f/'private/network_proxy_round315.json');auth=private['username']+':'+private['password'];logfile=f/'private'/(name+'-download-repair522.log');logfile.touch(mode=0o600,exist_ok=True);logfile.chmod(0o600)
  with logfile.open('a') as log:
   child=subprocess.Popen([str(f/'runtime/chisel'),'client','--auth',auth,link.data,'R:0.0.0.0:18831:127.0.0.1:18849'],cwd=R,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
  with LOCK:CHILDREN.append(child)
  for _ in range(5):
   if command(session,PROBE).strip().endswith('0'):return dict(result,phase='repaired',stopped_download_clients=len(stopped),new_download_client=child.pid)
   if child.poll() is not None:break
   time.sleep(1)
  return dict(result,phase='still_unreachable')
 except Exception as e:return dict(result,phase='error',error=type(e).__name__)
def main():
 seen={};proxy=None
 with (D/'download_repair522.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while not (D/'terminal.json').exists():
   with socket.socket() as sock:present=sock.connect_ex(('127.0.0.1',18849))==0
   if not present and (proxy is None or proxy.poll() is not None):
    with (D/'dedicated_asset_proxy522.log').open('a') as log:
     proxy=subprocess.Popen([str(PY),str(R/'scripts/skills_runtime_proxy_round408.py'),'--port','18849'],cwd=R,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True);CHILDREN.append(proxy)
   targets=[];now=time.time()
   for phase,seed in [('pilot',333),('confirmation',111)]:
    f=B/f'qwen36_skillsbench_persistent_r3_{phase}_s{seed}'
    for name,w in read(f/'retry_controller_round315.json').get('workers',{}).items():
     sid=w.get('session_id')
     if w.get('phase') in ('installing','running','ready') and sid and now-seen.get(sid,0)>90:targets.append((f,name,sid));seen[sid]=now
   with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:results=list(pool.map(repair,targets))
   if results:
    with (D/'download_repairs522.jsonl').open('a') as out:
     for result in results:out.write(json.dumps(result)+'\n')
   (D/'download_repair522_status.json').write_text(json.dumps(dict(at=time.time(),checked=len(results),repaired=sum(x['phase']=='repaired' for x in results),healthy=sum(x['phase']=='healthy' for x in results),still_unreachable=sum(x['phase'] in ('still_unreachable','error','link_unavailable') for x in results),asset_proxy_port=18849),indent=2))
   with LOCK:
    for child in CHILDREN:
     if child.poll() is not None:child.wait()
   time.sleep(10)
  for child in CHILDREN:
   if child.poll() is None:child.terminate()
  for child in CHILDREN:
   try:child.wait(timeout=10)
   except subprocess.TimeoutExpired:child.kill();child.wait()
if __name__=='__main__':main()
