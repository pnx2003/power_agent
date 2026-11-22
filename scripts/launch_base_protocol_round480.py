import json,os,subprocess,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');R=ROOT/'artifacts/experiment_completion_round480_20261101';PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKIO_WORKER_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONPATH=str(ROOT))
for k in list(env):
 if k.lower() in ['http_proxy','https_proxy','all_proxy']:env.pop(k)
launched=[]
for j in json.loads((R/'base_protocol_registration.json').read_text())['jobs']:
 old=json.loads(Path(j['old_supervisor']).read_text())
 try:os.kill(old['supervisor_pid'],15)
 except ProcessLookupError:pass
 f=Path(j['folder']);state=f/'supplement_supervisor.json'
 with (f/'supplement.log').open('a') as log:
  p=subprocess.Popen([str(PY),'-u',str(ROOT/'scripts/process_supervisor_round457.py'),'--state',str(state),'--',str(ROOT/'.venvs/paper_baselines_round401/bin/python') if 'tb_' in j['script'] else str(PY),'-u',str(ROOT/'scripts'/j['script']),'--job',j['spec']],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 launched.append(dict(id=j['id'],supervisor_pid=p.pid,tasks=j['tasks']))
(R/'base_protocol_launch.json').write_text(json.dumps(dict(at=time.time(),jobs=launched),indent=2));print(json.dumps(launched))
