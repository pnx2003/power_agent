"""Resume unfinished Automation evaluations with balanced Qwen dispatch and more GLM actors."""
import fcntl,json,os,signal,subprocess,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');R=ROOT/'artifacts/resource_fill_round483_20261102';R.mkdir(exist_ok=True)
PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
reg=json.loads((ROOT/'artifacts/qwen35_resume_round482_20261102/registration.json').read_text())
jobs=[j for j in reg['jobs'] if j['kind']=='automationbench']
selected=[];before=[]
for j in jobs:
 folder=Path(j['folder']);spec=Path(j['spec']);state=folder/'status.json'
 status=json.loads(state.read_text()) if state.exists() else {}
 before.append(dict(id=j['id'],status=status))
 if status.get('phase') in ['finished','reused_complete']:continue
 data=json.loads(spec.read_text());(R/(j['id']+'_before.json')).write_text(json.dumps(data,indent=2))
 if j['model']=='glm':data['concurrency']=16
 elif data['policy']=='gwa_author':data['concurrency']=6
 spec.write_text(json.dumps(data,indent=2));selected.append(j)
(R/'before.json').write_text(json.dumps(dict(at=time.time(),jobs=before),indent=2))
stopping=[]
for j in selected:
 path=Path(j['folder'])/'resume482_supervisor.json'
 if not path.exists():continue
 state=json.loads(path.read_text())
 if state.get('exit_code') is None:
  try:os.kill(state['supervisor_pid'],signal.SIGTERM);stopping.append(state['supervisor_pid'])
  except ProcessLookupError:pass
until=time.monotonic()+40
while time.monotonic()<until:
 live=[]
 for pid in stopping:
  path=Path('/proc')/str(pid)/'stat'
  try:
   if not path.read_text().rsplit(')',1)[1].split()[0]=='Z':live.append(pid)
  except FileNotFoundError:pass
 if not live:break
 time.sleep(.5)
else:raise RuntimeError('Supervisors still finishing shutdown: '+str(live))
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKIO_WORKER_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONPATH=str(ROOT))
for k in list(env):
 if k.lower() in ['http_proxy','https_proxy','all_proxy']:env.pop(k)
launched=[]
for j in selected:
 folder=Path(j['folder'])
 with (folder/'coordinator.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 with (folder/'resume483.log').open('a') as log:
  p=subprocess.Popen([str(PY),'-u',str(ROOT/'scripts/process_supervisor_round457.py'),'--state',str(folder/'resume482_supervisor.json'),'--',str(PY),'-u',str(ROOT/'scripts'/j['script']),'--job',j['spec']],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 launched.append(dict(id=j['id'],pid=p.pid,concurrency=json.loads(Path(j['spec']).read_text())['concurrency']))
(R/'launch.json').write_text(json.dumps(dict(at=time.time(),jobs=launched,qwen_per_host_cap=12,glm_request_cap=32),indent=2));print(json.dumps(launched))
