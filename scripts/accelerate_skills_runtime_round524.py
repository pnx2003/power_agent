"""Adopt the cached runtime on preparing VMs; leave live agents untouched."""
import concurrent.futures,json,os,sys,time,collections
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));A=R/'artifacts';D=A/'skills_image_audit_round524_20261105'
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
from power_agent.agentbay_key_pool_round395 import install,PRIVATE
install()
from agentbay import AgentBay
from loguru import logger
logger.remove()
KEY=json.loads(PRIVATE.read_text())['keys'][0]
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def targets():
 fs=[];fs.extend(Path(j['folder']) for j in read(A/'qwen36_fast_completion_round523_20261105/registration.json').get('jobs',[]));fs.extend(Path(j['folder']) for j in read(A/'qwen36_legacy_skills_round522_20261105/registration.json').get('jobs',[]))
 fs.extend(A/f'exploration_window_round509_20261103/jobs/{model}_skillsbench_coupled_recovery_{ph}_s111' for model in ('qwen36','qwen35','glm') for ph in ('pilot','confirmation','remaining'))
 out=[]
 for f in fs:
  for n,w in read(f/'retry_controller_round315.json').get('workers',{}).items():
   if w.get('phase')=='installing' and w.get('session_id'):out.append((f,n,w['session_id']))
 return out
def fix(t):
 f,n,sid=t;o=dict(folder=str(f),worker=n,session_id=sid,at=time.time())
 try:
  s=AgentBay(api_key=KEY).get(sid).session
  if not s:return dict(o,phase='session_unavailable')
  q=s.command.run('if test -f /tmp/skillsbench-official/ready; then echo READY; elif test -x /tmp/skillsbench-official/python/bin/python3; then echo PREPARING; else echo TRANSFERRING; fi',timeout_ms=10000)
  if not q.success:return dict(o,phase='probe_failed')
  state=q.output.strip()
  if state!='PREPARING':return dict(o,phase=state)
  p='/tmp/skillsbench-official/cached-runtime524.py';u=s.file_system.write_file(p,(R/'scripts/skills_cached_runtime_install_round524.py').read_text())
  if not u.success:return dict(o,phase='upload_failed')
  q=s.command.run('pgrep -f "^python3 /tmp/skillsbench-official/cached-runtime524.py$" >/dev/null || nohup python3 /tmp/skillsbench-official/cached-runtime524.py >/tmp/skillsbench-official/cached-runtime524.log 2>&1 </dev/null &',timeout_ms=10000)
  return dict(o,phase='cached_runtime_install_started' if q.success else 'launch_failed')
 except Exception as e:return dict(o,phase='error',error=type(e).__name__)
def main():
 while not (D/'runtime_ready.json').exists():time.sleep(2)
 while True:
  ts=targets()
  with concurrent.futures.ThreadPoolExecutor(max_workers=6) as p:out=list(p.map(fix,ts))
  x=dict(at=time.time(),workers=len(out),phases=dict(collections.Counter(r['phase'] for r in out)),rows=out);tmp=D/'runtime_adoption.tmp';tmp.write_text(json.dumps(x,indent=2));tmp.replace(D/'runtime_adoption.json')
  if not ts and (A/'qwen36_fast_completion_round523_20261105/terminal.json').exists():break
  time.sleep(30)
if __name__=='__main__':main()
