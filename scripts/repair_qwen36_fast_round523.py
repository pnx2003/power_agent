"""Repair Skills download/runtime preparation; keep agents and first-valid results."""
import concurrent.futures,fcntl,json,os,signal,socket,subprocess,sys,time,shlex
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));A=R/'artifacts';D=A/'qwen36_fast_completion_round523_20261105';B=A/'exploration_window_round509_20261103/jobs';PY=A/'clawarena_team_env_round305/bin/python'
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
from power_agent.agentbay_key_pool_round395 import install,PRIVATE
install()
from agentbay import AgentBay
from loguru import logger
logger.remove()
from power_agent.skills_installer_registry_round418 import PATCH_CODE
KEY=json.loads(PRIVATE.read_text())['keys'][0]
# The original repair owns/reaps only download clients, never model relays.
source=(R/'scripts/repair_skills_download_channels_round515.py').read_text();source=source[:source.index('def main():')]
source=source.replace("state.get('phase')!='installing'", "state.get('phase') not in ('installing','running','ready','failed')")
ns={'__name__':'download_repair520'};exec(compile(source,'download_repair520','exec'),ns)

def read(p):return json.loads(p.read_text()) if p.exists() else {}
def targets():
 out=[]
 for j in read(D/'registration.json').get('jobs',[]):
  f=Path(j['folder']);m=read(f/'manifest.json').get('rows',[])
  if m and all(r.get('valid') for r in m):continue
  for name,w in read(f/'retry_controller_round315.json').get('workers',{}).items():
   if w.get('session_id') and w.get('phase') not in ('finished','drained_duplicate'):out.append((f,name,w['session_id']))
 return out

def patch(t):
 f,name,sid=t;o=dict(folder=str(f),worker=name,session_id=sid,at=time.time())
 try:
  s=AgentBay(api_key=KEY).get(sid).session
  if not s:return dict(o,phase='session_unavailable')
  # Existing running BenchFlow processes retain their code; subsequent trials
  # get the same-version install guard without changing ACP or its prompts.
  command='/tmp/skillsbench-official/env/bin/python -c '+shlex.quote(PATCH_CODE)
  r=s.command.run(command,timeout_ms=15000)
  if not r.success:return dict(o,phase='runtime_patch_failed')
  result=json.loads(r.output);o['runtime_reuse']=result.get('pinned_runtime_reuse',False)
  u=s.file_system.write_file('/tmp/skills-build-transports-round398.py',(R/'scripts/skills_build_transports_round398.py').read_text())
  if u.success:
   r=s.command.run('sudo python3 /tmp/skills-build-transports-round398.py',timeout_ms=15000);o['build_transport']=r.success
  o['download']=ns['repair'](t)['phase'];return dict(o,phase='patched')
 except Exception as e:return dict(o,phase='error',error=type(e).__name__)

def main():
 with (D/'repair.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   ts=targets()
   if not ts:
    if (D/'terminal.json').exists():break
    time.sleep(10);continue
   with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:rows=list(pool.map(patch,ts))
   p=D/'repair_status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(at=time.time(),workers=len(rows),patched=sum(r['phase']=='patched' for r in rows),rows=rows),indent=2));tmp.replace(p)
   with (D/'repair_history.jsonl').open('a') as out:
    for r in rows:out.write(json.dumps(r)+'\n')
   for child in ns['CHILDREN']:
    if child.poll() is not None:child.wait()
   time.sleep(120)
if __name__=='__main__':main()
