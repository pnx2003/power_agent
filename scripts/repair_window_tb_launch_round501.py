"""Start TB wrappers correctly and re-arm the identical absolute deadline."""
import json,os,signal,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/experiment_window_round501_20261102';A=R/'artifacts';PY=A/'clawarena_team_env_round305/bin/python';TB=A/'qwen35_resume_round482_20261102/tb_python';reg=json.loads((D/'registration.json').read_text());env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',RESEARCH_BACKGROUND_JOB='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
for k in list(env):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
started=[]
for j in reg['jobs']:
 if j['kind']!='tb_baseline_missing':continue
 f=Path(j['folder'])
 with (f/'window501.log').open('a') as log:
  p=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',j['supervisor_state'],'--',str(TB),str(R/'scripts'/j['runner']),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 started.append(dict(id=j['id'],supervisor_pid=p.pid))
state=D/'deadline_supervisor.json';old=json.loads(state.read_text())['supervisor_pid'];cmd=Path('/proc')/str(old)/'cmdline';assert str(state).encode() in cmd.read_bytes().split(b'\0')
os.kill(old,signal.SIGTERM)
for _ in range(50):
 p=Path('/proc')/str(old)/'stat'
 if not p.exists() or p.read_text().rsplit(')',1)[1].split()[0]=='Z':break
 time.sleep(.2)
else:raise RuntimeError('Timer supervisor has not exited')
with (D/'deadline.log').open('a') as log:
 p=subprocess.Popen(['/usr/bin/python3',str(R/'scripts/process_supervisor_round457.py'),'--state',str(state),'--','/usr/bin/python3',str(R/'scripts/stop_experiment_window_round501.py')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
launch=json.loads((D/'launch.json').read_text());launch['supervisors']['deadline']=p.pid;launch['tb_repair_launch']=started;(D/'launch.json').write_text(json.dumps(launch,indent=2));print(json.dumps(dict(tb=started,deadline_pid=p.pid,deadline_unchanged=reg['deadline_beijing'])))
