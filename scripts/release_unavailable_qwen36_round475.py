"""Release only warm workers whose Qwen3.6 model service has been stopped."""
import concurrent.futures,json,os,signal,time
from pathlib import Path
from scripts.queue_skills_tuning_round416 import read,write
from scripts.process_supervisor_round457 import processes,descendants
from power_agent.skills_vm_pool_round376 import offer
ROOT=Path('/cpfs01/pnx/power_agent');RUN=ROOT/'artifacts/skills_throughput_repair_round475_20261101';OLD=ROOT/'artifacts/skills_parameter_reuse_round469_20261101'

def release(target):
 from agentbay import AgentBay
 from loguru import logger
 logger.remove();logger.disable('agentbay')
 sid=target['session'];owner=read(ROOT/'artifacts/agentbay_key_pool_round395/owners'/f'{sid}.json')['key_id'];keys=read(Path('/cpfs01/pnx/.codex_lhy/agentbay_key_pool_round395.json'))['keys'];client=AgentBay(api_key=next(k for k in keys if k.endswith(owner)));session=client.get(sid).session
 commands=['unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY']
 for pid in target['remote_pids']:
  assert str(pid).isdigit();commands.append(f'sudo kill -TERM -- -{pid} 2>/dev/null || true')
 commands.append('sudo docker ps -aq | xargs -r sudo docker rm -f >/dev/null')
 result=session.command.run('\n'.join(commands),timeout_ms=45000)
 if not result.success:raise RuntimeError('Cannot stop the retired worker task: '+str(result.error_message)[:180])
 offer(sid,target['folder']);return dict(session=sid,source=target['folder'],released=True)

def main():
 ctl=read(OLD/'supervisor_status.json');daemon=ctl['child_pid'];status=read(OLD/'status.json');jobs=[j for j in read(OLD/'registration.json')['jobs'] if j['tag']=='qwen36'];trees=set();targets=[]
 os.kill(daemon,signal.SIGSTOP)
 try:
  for j in jobs:
   folder=Path(j['folder']);write(folder/'stop_new_tasks_round433.json',dict(at=time.time(),reason='Qwen3.6 endpoints are stopped; release warm VM for Qwen3.5 search.'))
   pid=status['active'][j['id']];tree=descendants(processes(),pid)|{pid};trees|=tree
   for p in tree:
    try:os.kill(p,signal.SIGSTOP)
    except ProcessLookupError:pass
   manifest=read(folder/'manifest.json');write(RUN/(j['id']+'_manifest_before.json'),manifest)
   state=read(folder/'retry_controller_round315.json')
   for wname,w in state.get('workers',{}).items():
    sid=w.get('session_id')
    if not sid:continue
    rp=[]
    for row in manifest.get('rows',[]):
     if row.get('worker')==wname and row.get('phase')=='running':
      for p in (folder/'trials'/'thought05'/row['task']).glob('attempt*/launch.json'):
       d=read(p)
       if d.get('session_id')==sid:rp.append(str(d['remote_pid']))
    targets.append(dict(session=sid,folder=str(folder),remote_pids=rp))
   for row in manifest['rows']:
    if not row.get('valid'):row.update(phase='deferred_backend_unavailable',valid=False,reward=None,error='Qwen3.6 model service stopped; no method score assigned.')
   write(folder/'manifest.json',manifest)
  # The frozen local workers cannot publish another row while state is amended.
  for p in trees:
   try:os.kill(p,signal.SIGTERM);os.kill(p,signal.SIGCONT)
   except ProcessLookupError:pass
  with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
   futures={pool.submit(release,t):t for t in targets};rows=[]
   for f in concurrent.futures.as_completed(futures):
    try:rows.append(f.result())
    except Exception as exc:rows.append(dict(session=futures[f]['session'],error=str(exc)[:300]))
    write(RUN/'release_results.json',dict(at=time.time(),rows=rows))
 finally:os.kill(daemon,signal.SIGCONT)
 print(json.dumps(dict(released=sum(x.get('released',False) for x in rows),total=len(targets))))
if __name__=='__main__':main()
