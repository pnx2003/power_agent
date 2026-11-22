import fcntl,json,os,subprocess,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');R=ROOT/'artifacts/qwen35_resume_round482_20261102';PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python';PAPER=ROOT/'.venvs/paper_baselines_round401/bin/python'
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKIO_WORKER_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONPATH=str(ROOT))
for k in list(env):
 if k.lower() in ['http_proxy','https_proxy','all_proxy']:env.pop(k)
launched=[]
for j in json.loads((R/'skills_registration.json').read_text())['jobs']:
 folder=Path(j['folder'])
 with (folder/'coordinator.lock').open('a') as check:
  try:fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:launched.append(dict(id=j['id'],phase='already_owned'));continue
 state=folder/'resume482_supervisor.json'
 with (folder/'resume482.log').open('a') as log:
  command=[str(PY),'-u',str(ROOT/'scripts/process_supervisor_round457.py'),'--state',str(state),'--',str(PAPER if j['kind']=='terminalbench' else PY),'-u',str(ROOT/'scripts'/j['script']),'--job',j['spec']]
  p=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 launched.append(dict(id=j['id'],phase='launched',supervisor_pid=p.pid,model=j['model'],kind=j['kind']))
(R/'skills_launch.json').write_text(json.dumps(dict(at=time.time(),host=os.uname().nodename,jobs=launched),indent=2));print(json.dumps(launched))
