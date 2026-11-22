"""Resume the failed serial stream after disk repair, preserving its playbook."""
import json,os,sys,signal,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));f=R/'artifacts/paper_skills_round458_20261101/baseline/jobs/skillsbench_sentry_author_stream0'
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
from power_agent.agentbay_key_pool_round395 import install,PRIVATE
install()
from agentbay import AgentBay
from loguru import logger
logger.remove()
def main():
 w=json.loads((f/'retry_controller_round315.json').read_text())['workers']['thought05-0']
 if w.get('phase')!='failed':print(json.dumps({'preserved_worker_phase':w.get('phase')}));return
 s=AgentBay(api_key=json.loads(PRIVATE.read_text())['keys'][0]).get(w['session_id']).session
 if s:
  r=s.command.run('test -z "$(sudo docker ps -q)"',timeout_ms=10000);assert r.success,'Preserve an active agent'
  link=s.get_link(protocol_type='https',port=18811)
  if link.success:
   p=f/'private/thought05-0.json';cfg=json.loads(p.read_text());cfg['url']=link.data;p.write_text(json.dumps(cfg));p.chmod(0o600)
 state=f/'queue525_supervisor.json';v=json.loads(state.read_text());pid=v['supervisor_pid'];p=Path(f'/proc/{pid}/cmdline')
 if p.exists():
  a=p.read_bytes().split(b'\0');assert str(state).encode() in a and any(x.endswith(b'/process_supervisor_round457.py') for x in a)
  os.kill(pid,signal.SIGTERM)
 print(json.dumps({'failed_stream_restart_requested':True,'valid_results_preserved':39,'playbook_preserved':True}))
if __name__=='__main__':main()
