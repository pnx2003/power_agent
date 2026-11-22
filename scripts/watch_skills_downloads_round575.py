"""Keep download tunnels alive independently of evaluator restarts."""
import os,sys,json,time,concurrent.futures,shlex
from pathlib import Path
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
from loguru import logger
logger.remove()
from dotenv import load_dotenv
load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R))
from power_agent.agentbay_key_pool_round395 import install
install()
from agentbay import AgentBay
from power_agent.skills_installer_registry_round418 import ensure_download_proxy
D=Path(os.environ.get('SKILLS_WATCH_OUTPUT',str(R/'artifacts/skills_environment_repair_round575_20261112')));S=Path(os.environ.get('SKILLS_WATCH_RUN_ROOT',str(R/'artifacts/qwen36_skills_phase_round560_20261110')))
ARMS=os.environ.get('SKILLS_WATCH_ARMS','mild_fcd,mild_static,local_fast_mild_fcd,local_fast_mild_static').split(',')
D.mkdir(parents=True,exist_ok=True)
def command(session,text,timeout=30):
 x=session.command.run(text,timeout_ms=timeout*1000)
 if not x.success or x.exit_code!=0:raise RuntimeError((x.stderr or x.stdout or 'VM command failed')[-350:])
 return x.stdout or ''
def check(item):
 arm,name,sid,folder=item;out=dict(arm=arm,worker=name,session_id=sid)
 try:
  session=AgentBay().get(sid).session
  if session is None:raise RuntimeError('VM session missing')
  ensure_download_proxy(session,command,folder)
  probe="curl --head --connect-timeout 5 --max-time 20 --silent --output /dev/null --write-out '%{http_code}' --proxy http://172.17.0.1:18831 http://skillsbench-runtime.local/verifier-tools.tar.gz"
  out['bridge_status']=command(session,probe,timeout=25).strip();out['healthy']=out['bridge_status']=='200'
  free=int(command(session,'python3 -c '+shlex.quote("import shutil; print(shutil.disk_usage('/').free)"),timeout=15).strip())
  out['free_gib']=round(free/1024**3,2)
  if free<8*1024**3:
   from power_agent.skills_vm_space_round575 import ensure_space
   rows=json.loads((folder/'manifest.json').read_text())['rows']
   out['disk_cleanup']=json.loads(ensure_space(session,command,rows))

 except Exception as e:out.update(healthy=False,error=str(e)[:350])
 return out
while True:
 items=[];complete=True
 for arm in ARMS:
  folder=S/arm/'remaining'
  if not (folder/'manifest.json').exists() or not (folder/'retry_controller_round315.json').exists():complete=False;continue
  rows=json.loads((folder/'manifest.json').read_text())['rows']
  if any(not r.get('valid') for r in rows):complete=False
  workers=json.loads((folder/'retry_controller_round315.json').read_text())['workers']
  for name,w in workers.items():
   if w.get('phase') in ('running','installing') and w.get('session_id'):items.append((arm,name,w['session_id'],folder))
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:rows=list(pool.map(check,items))
 result=dict(at=time.time(),healthy=sum(x.get('healthy',False) for x in rows),checked=len(rows),workers=rows)
 p=D/'download_health.tmp';p.write_text(json.dumps(result,indent=2));p.replace(D/'download_health.json')
 if complete:break
 time.sleep(120)
