import json,os,subprocess,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');R=ROOT/'artifacts/experiment_completion_round480_20261101';PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKIO_WORKER_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONPATH=str(ROOT))
for k in list(env):
 if k.lower() in ['http_proxy','https_proxy','all_proxy']:env.pop(k)
with (R/'skills_promotion_supervisor.log').open('a') as log:
 p=subprocess.Popen([str(PY),'-u',str(ROOT/'scripts/process_supervisor_round457.py'),'--state',str(R/'skills_promotion_supervisor.json'),'--',str(PY),'-u',str(ROOT/'scripts/watch_skills_full_round480.py')],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
print(p.pid)
