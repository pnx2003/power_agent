"""Deploy persistent environment builds to live Skills VMs during this window."""
import concurrent.futures,json,os,sys,time,shlex
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));A=R/'artifacts';D=A/'fifteen_hour_queue_round525_20261105'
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
def main():
 seen=set();history=[];reg=read(D/'registration.json')
 while time.time()<reg['deadline_epoch']:
  folders=[A/f'exploration_window_round509_20261103/jobs/{m}_skillsbench_coupled_recovery_{p}_s111' for m in ('qwen35','qwen36','glm') for p in ('pilot','confirmation','remaining')]
  for directory in ('qwen36_fast_completion_round523_20261105','qwen36_legacy_skills_round522_20261105','fifteen_hour_queue_round525_20261105'):
   folders.extend(Path(j['folder']) for j in read(A/directory/'registration.json').get('jobs',[]) if j.get('benchmark')=='skillsbench')
  targets={w['session_id']:dict(folder=str(f),worker=n,session_id=w['session_id']) for f in folders for n,w in read(f/'retry_controller_round315.json').get('workers',{}).items() if w.get('session_id') and w.get('phase') in ('running','installing','ready') and w['session_id'] not in seen}
  def deploy(t):
   try:
    s=AgentBay(api_key=KEY).get(t['session_id']).session
    code="from pathlib import Path; p=Path('/tmp/skillsbench-official/prewarm425.py'); p.parent.mkdir(parents=True,exist_ok=True); p.write_text("+repr((R/'scripts/skills_environment_prewarm_round425.py').read_text())+")"
    r=s.command.run('python3 -c '+shlex.quote(code),timeout_ms=15000)
    if r.success:seen.add(t['session_id'])
    return dict(t,at=time.time(),deployed=r.success)
   except Exception as e:return dict(t,at=time.time(),deployed=False,error=type(e).__name__)
  with concurrent.futures.ThreadPoolExecutor(max_workers=8) as p:
   futures=[p.submit(deploy,t) for t in targets.values()]
   for future in concurrent.futures.as_completed(futures):
    history.append(future.result());tmp=D/'prewarm_deployment.tmp';tmp.write_text(json.dumps(dict(at=time.time(),deployed_sessions=len(seen),rows=history),indent=2));tmp.replace(D/'prewarm_deployment.json')
  time.sleep(60)
if __name__=='__main__':main()
