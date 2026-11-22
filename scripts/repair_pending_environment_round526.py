"""Repair observed disk exhaustion and retire one redundant environment build."""
import json,os,sys,shlex,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));D=R/'artifacts/qwen36_finish_repair_round526_20261106';F=R/'artifacts/paper_skills_round458_20261101/baseline/jobs/skillsbench_sentry_author_stream0'
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
os.environ.update(SKILLSBENCH_RUN_DIR=str(F),AGENTBAY_LOG_LEVEL='CRITICAL')
from power_agent.agentbay_key_pool_round395 import install,PRIVATE
install()
from agentbay import AgentBay
from loguru import logger
logger.remove()
from scripts import run_skillsbench_official_round310 as base
KEY=json.loads(PRIVATE.read_text())['keys'][0]
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def main():
 result={};s=AgentBay(api_key=KEY).get('s-04pomilunyidunti3').session
 if s:result['sentry_space']=json.loads(base.ensure_runtime_space(s))
 origin=R/'artifacts/exploration_window_round509_20261103/jobs/qwen36_skillsbench_coupled_recovery_remaining_s111';w=read(origin/'retry_controller_round315.json').get('workers',{}).get('thought05-1',{});sid=w.get('session_id')
 if sid:
  s=AgentBay(api_key=KEY).get(sid).session
  if s:
   launches=[]
   for p in (origin/'trials/thought05/latex-formula-extraction').glob('attempt*/launch.json'):
    l=read(p)
    if l.get('session_id')==sid:launches.append((int(p.parent.name.removeprefix('attempt')),l))
   if launches:
    l=max(launches,key=lambda t:t[0])[1];pid=int(l['remote_pid']);remote=l['command'][l['command'].index('--jobs-dir')+1]
    code="""import subprocess,pathlib,os,signal,json
assert not subprocess.check_output(['sudo','docker','ps','-q']).strip(), 'Preserve active agent'
p=pathlib.Path('/tmp/skillsbench-official/persistent-build525/latex-formula-extraction/worker_pid')
if p.exists():
 build_pid=int(p.read_text());q=pathlib.Path('/proc/'+str(build_pid)+'/cmdline')
 if q.exists() and b'--prepare-worker525' in q.read_bytes():os.killpg(build_pid,signal.SIGTERM)
pid="""+str(pid)+"""
p=pathlib.Path('/proc/'+str(pid)+'/cmdline')
if p.exists():
 assert """+repr(remote.encode())+""" in p.read_bytes()
 os.killpg(pid,signal.SIGTERM)
pathlib.Path("""+repr(remote+'.rc')+""").write_text('75')
print(json.dumps({'redundant_latex_build_retired':True,'agent_started':False}))
"""
    x=s.command.run('sudo python3 -c '+shlex.quote(code),timeout_ms=15000);result['latex_cleanup']=json.loads(x.output) if x.success else {'preserved':True}
 (D/'environment_repair_result.json').write_text(json.dumps(dict(at=time.time(),**result),indent=2));print(json.dumps(result))
if __name__=='__main__':main()
