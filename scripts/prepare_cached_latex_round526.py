"""Move an infrastructure-only retry to an idle VM with the exact task image."""
import copy,json,os,shlex,shutil,signal,sys,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));A=R/'artifacts';D=A/'qwen36_finish_repair_round526_20261106';sid='s-04pomkj7t08ciuekq';task='latex-formula-extraction'
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
from power_agent.agentbay_key_pool_round395 import install,PRIVATE
install()
from power_agent.skills_vm_pool_round376 import locked
from agentbay import AgentBay
from loguru import logger
logger.remove()
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
def main():
 if (D/'registration.json').exists():print('Cached retry already registered');return
 source=A/'exploration_window_round509_20261103/jobs/qwen35_skillsbench_coupled_recovery_remaining_s111';origin=A/'exploration_window_round509_20261103/jobs/qwen36_skillsbench_coupled_recovery_remaining_s111';f=D/'jobs/qwen36_cached_latex_s111';f.mkdir(parents=True,exist_ok=True)
 key=json.loads(PRIVATE.read_text())['keys'][0];s=AgentBay(api_key=key).get(sid).session
 assert s
 r=s.command.run('test -f /tmp/skillsbench-official/ready && sudo docker image inspect local/skillsbench-prepared425-latex-formula-extraction:latest >/dev/null && test -z "$(sudo docker ps -q)"',timeout_ms=10000);assert r.success,'Cached source is no longer idle'
 state=read(source/'retry_controller_round315.json');name=next(n for n,w in state['workers'].items() if w.get('session_id')==sid);assert state['workers'][name]['phase']=='finished'
 with locked() as pool:
  assert pool['sessions'].get(sid,{}).get('owner') in (None,str(source),str(f),'primary-pool')
  pool['sessions'][sid]=dict(owner=str(f),source=str(source),reason='Exact prepared task image for Qwen3.6 missing-only retry')
 old=read(origin/'manifest.json');row=next(r for r in old['rows'] if r['task']==task);assert not row.get('valid')
 # The current attempt is environment preparation, with no agent container.
 latest=read(Path(row['attempt_directory'])/'launch.json');old_session=AgentBay(api_key=key).get(latest['session_id']).session
 remote=latest['command'][latest['command'].index('--jobs-dir')+1];pid=int(latest['remote_pid'])
 code="""import os,signal,pathlib,subprocess
assert not subprocess.check_output(['sudo','docker','ps','-q']).strip(), 'Agent already active; preserve it'
p=pathlib.Path('/proc/"""+str(pid)+"""/cmdline')
if p.exists():
 assert """+repr(remote.encode())+""" in p.read_bytes(), 'Attempt process identity changed'
 os.killpg("""+str(pid)+""",signal.SIGTERM)
pathlib.Path("""+repr(remote+'.rc')+""").write_text('75')
"""
 write(origin/'stop_new_tasks_round433.json',dict(repair_round=526,at=time.time(),reason='Continue current organize task; move only unstarted latex agent to prepared VM'))
 if old_session is not None:
  result=old_session.command.run('sudo python3 -c '+shlex.quote(code),timeout_ms=10000);assert result.success,'Could not drain infrastructure-only attempt'
 j=copy.deepcopy(read(origin/'job.json'));j.update(id=f.name,folder=str(f),tasks=[task],concurrency=1,environment_preparation_limit=1,prior_sources=[str(origin)],reused={})
 write(f/'job.json',j);m=copy.deepcopy(old);m['rows']=[copy.deepcopy(row)];m['rows'][0].update(phase='queued',error=None,attempt_limit=len(row.get('attempts',[]))+2);m['run']=str(f)
 for n in ['runtime','runtime.tar.gz','tasks.tar.gz','tasks_repair_round320.tar.gz','official_agent_runtime_round320.tar.gz','environment_overrides_round320']:
  p=f/n
  if not p.exists():p.symlink_to((origin/n).resolve())
 (f/'private').mkdir(exist_ok=True);shutil.copyfile(origin/'private/network_proxy_round315.json',f/'private/network_proxy_round315.json');(f/'private/network_proxy_round315.json').chmod(0o600)
 cfg=read(source/'private'/(name+'.json'));link=s.get_link(protocol_type='https',port=18811);assert link.success;cfg['url']=link.data
 write(f/'private/thought05-0.json',cfg);(f/'private/thought05-0.json').chmod(0o600)
 write(f/'manifest.json',m);write(f/'manifest_before_retry_round315.json',m);write(f/'retry_controller_round315.json',dict(workers={'thought05-0':dict(session_id=sid)}))
 for n in ['physical_calls.jsonl','research_replies.jsonl']:
  p=origin/n
  if p.exists():
   with (f/n).open('w') as o:
    for line in p.open():
     if line.endswith('\n') and json.loads(line).get('scenario')==task:o.write(line)
 job=dict(id=f.name,tag='qwen36',benchmark='skillsbench',folder=str(f),spec=str(f/'job.json'),planned=1,runner='run_experiment_job_round509.py',origin=str(origin))
 write(D/'registration.json',dict(at=time.time(),jobs=[job],origins=[dict(folder=str(origin))],protocol='Exact policy/seed/task/budgets retained; reuse a completed task image from idle VM. No agent files or results are transferred between models.'))
 print(json.dumps(dict(registered=True,reused_session=sid,task=task)))
if __name__=='__main__':main()
