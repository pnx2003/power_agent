"""Apply transport repairs to pending builds without restarting any active agent."""
import json,os,sys,shlex,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));D=R/'artifacts/qwen36_finish_repair_round526_20261106';B=R/'artifacts/exploration_window_round509_20261103/jobs'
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
def fix(task,phase,papers=False):
 f=B/f'qwen36_skillsbench_coupled_recovery_{phase}_s111';rows=read(f/'manifest.json').get('rows',[]);row=next(r for r in rows if r['task']==task)
 if row.get('valid'):return dict(task=task,already_complete=True)
 w=read(f/'retry_controller_round315.json').get('workers',{}).get(row.get('worker'),{});sid=w.get('session_id')
 if not sid:return None
 s=AgentBay(api_key=KEY).get(sid).session
 if not s:return None
 prefix="from pathlib import Path; Path('/tmp/skillsbench-official/papers-cache-ready526').touch(); " if papers else ''
 code=prefix+"import sys; sys.argv=['skills-build-transports-round398.py']; exec("+repr((R/'scripts/skills_build_transports_round398.py').read_text())+",{'__name__':'__main__'})"
 q=s.command.run('sudo python3 -c '+shlex.quote(code),timeout_ms=20000)
 if not q.success:return dict(task=task,retry=True,stage='transport_patch')
 launches=[]
 for p in (f/'trials/thought05'/task).glob('attempt*/launch.json'):
  l=read(p)
  if l.get('session_id')==sid:launches.append((int(p.parent.name.removeprefix('attempt')),l))
 if not launches:return None
 l=max(launches,key=lambda x:x[0])[1];pid=int(l['remote_pid']);remote=l['command'][l['command'].index('--jobs-dir')+1]
 code="""import subprocess,pathlib,os,signal,json
if subprocess.check_output(['sudo','docker','ps','-q']).strip():
 print(json.dumps({'agent_preserved':True}));raise SystemExit(0)
p=pathlib.Path("""+repr('/tmp/skillsbench-official/persistent-build525/'+task+'/worker_pid')+""")
if p.exists():
 build=int(p.read_text());q=pathlib.Path('/proc/'+str(build)+'/cmdline')
 if q.exists() and b'--prepare-worker525' in q.read_bytes():os.killpg(build,signal.SIGTERM)
pid="""+str(pid)+""";p=pathlib.Path('/proc/'+str(pid)+'/cmdline')
if p.exists():
 assert """+repr(remote.encode())+""" in p.read_bytes()
 os.killpg(pid,signal.SIGTERM)
pathlib.Path("""+repr(remote+'.rc')+""").write_text('75')
print(json.dumps({'preparation_restarted':True,'agent_started':False}))
"""
 q=s.command.run('sudo python3 -c '+shlex.quote(code),timeout_ms=15000)
 return dict(task=task,session_id=sid,**(json.loads(q.output) if q.success else dict(retry=True,stage='preparation_drain')))
def main():
 done=set();rows=[]
 while len(done)<2:
  for task,phase,papers in [('python-scala-translation','pilot',False),('organize-messy-files','remaining',True)]:
   if task in done or papers and not (D/'papers_cache_ready.json').exists():continue
   try:r=fix(task,phase,papers)
   except Exception as e:r=dict(task=task,retry=True,error=type(e).__name__)
   if r:
    rows.append(dict(at=time.time(),**r))
    if not r.get('retry'):done.add(task)
  temp=D/'slow_transport_repair.tmp';temp.write_text(json.dumps(dict(at=time.time(),done=list(done),rows=rows),indent=2));temp.replace(D/'slow_transport_repair.json')
  if len(done)<2:time.sleep(30)
if __name__=='__main__':main()
