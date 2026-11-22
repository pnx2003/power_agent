"""Restart only stalled GLM Skills groups with the exact-byte upload repair."""
import json,os,signal,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/glm_joint_tuning_round505_20261103';reg=json.loads((D/'registration.json').read_text());out=[]
env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RESEARCH_BACKGROUND_JOB='1')
for k in list(env):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
for j in reg['jobs']:
 if j['benchmark']!='skills' or j['phase']!='pilot' or j['variant'] not in ['anchor_balanced','anchor_precision']:continue
 f=Path(j['folder']);rows=json.loads((f/'manifest.json').read_text());assert not any(r['phase']=='running' for r in rows['rows']),f
 state=f/'supervisor505.json';s=json.loads(state.read_text());pid=s['supervisor_pid'];cmd=Path('/proc')/str(pid)/'cmdline'
 if cmd.exists() and str(state).encode() in cmd.read_bytes().split(b'\0'):os.kill(pid,signal.SIGTERM)
 end=time.time()+35
 while time.time()<end:
  proc=Path('/proc')/str(pid)/'stat'
  if not proc.exists() or proc.read_text().rsplit(')',1)[1].split()[0]=='Z':break
  time.sleep(.2)
 else:raise RuntimeError('Old controller did not exit')
 for row in rows['rows']:
  if not row.get('valid'):row.update(phase='queued',error=None,attempt_limit=len(row.get('attempts',[]))+2)
 (f/'manifest.json').write_text(json.dumps(rows,indent=2));remaining=max(1,int(reg['deadline_epoch']-time.time()));py=R/'artifacts/clawarena_team_env_round305/bin/python'
 with (f/'upload_recovery508.log').open('a') as log:
  p=subprocess.Popen(['timeout','--signal=TERM','--kill-after=35s',str(remaining),str(py),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'upload_recovery508_supervisor.json'),'--',str(py),str(R/'scripts'/j['runner']),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 out.append(dict(job=j['id'],timeout_pid=p.pid,preserved_valid=sum(bool(x.get('valid')) for x in rows['rows'])))
p=R/'artifacts/full_validation_round507_20261103/skills_upload_recovery508.json';p.write_text(json.dumps(dict(at=time.time(),jobs=out,model_or_grading_changes=False),indent=2));print(json.dumps(out))
