"""Arm the 15-hour deadline and start the remaining runnable jobs."""
import json,os,subprocess,time,importlib.util
from datetime import datetime,timezone,timedelta
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/experiment_window_round501_20261102';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
if (D/'launch.json').exists():raise SystemExit('Window is already launched; deadline unchanged')
reg=json.loads((D/'registration.json').read_text());now=time.time();end=now+15*3600
reg.update(start_epoch=now,deadline_epoch=end,start_utc=datetime.fromtimestamp(now,timezone.utc).isoformat(),deadline_utc=datetime.fromtimestamp(end,timezone.utc).isoformat(),deadline_beijing=datetime.fromtimestamp(end,timezone(timedelta(hours=8))).isoformat());(D/'registration.json').write_text(json.dumps(reg,indent=2))
env=dict(os.environ,PYTHONPATH=str(R),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
for k in list(env):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
launched={}
for role,script,state,runtime in [('deadline','stop_experiment_window_round501.py','deadline_supervisor.json',Path('/usr/bin/python3')),('queue','run_experiment_window_round501.py','queue_supervisor.json',PY)]:
 with (D/(role+'.log')).open('a') as log:
  p=subprocess.Popen([str(runtime),'-u',str(R/'scripts/process_supervisor_round457.py'),'--state',str(D/state),'--',str(runtime),'-u',str(R/'scripts'/script)],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 launched[role]=p.pid
(D/'launch.json').write_text(json.dumps(dict(at=now,supervisors=launched,deadline_beijing=reg['deadline_beijing'],original_experiments_stopped=0,matplotlib_available=importlib.util.find_spec('matplotlib') is not None),indent=2));print(json.dumps(dict(supervisors=launched,deadline_beijing=reg['deadline_beijing'],original_experiments_stopped=0)))
