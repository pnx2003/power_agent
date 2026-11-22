"""Load the image fix in cohorts whose only unfinished work is environment setup."""
import json,os,signal,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');P=R/'artifacts/qwen35_evidence_priority_round593_20261114';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
allowed={'fix-build-agentops','latex-formula-extraction','multilingual-video-dubbing'}
folders=[P/x for x in ['jobs/skills_fcd_s333','jobs/skills_matched_static_s333','skills_seed111_full599/jobs/skills_base_s111_round599','skills_followup598/jobs/skills_temperature_only_s333_round598']]
selected=[]
for folder in folders:
 rows=json.loads((folder/'manifest.json').read_text())['rows'];pending=[r for r in rows if not r.get('valid')]
 if not pending or any(r['task'] not in allowed or r.get('execution_stage') not in (None,'environment_build') for r in pending):continue
 selected.append(folder)
 st=json.loads((folder/'supervisor.json').read_text())
 try:os.kill(st['supervisor_pid'],signal.SIGTERM)
 except ProcessLookupError:pass
started=time.monotonic()
while time.monotonic()-started<45:
 alive=False
 for folder in selected:
  pid=json.loads((folder/'supervisor.json').read_text())['supervisor_pid']
  try:alive|=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
  except OSError:pass
 if not alive:break
 time.sleep(1)
env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')};env.update(PYTHONPATH=str(R)+':/cpfs01/pnx/terminal-bench-2-1',AGENTBAY_LOG_LEVEL='CRITICAL',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
result=[]
for folder in selected:
 with (folder/'dispatch.log').open('ab') as log:
  child=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(folder/'supervisor.json'),'--',str(PY),str(R/'scripts/run_priority_job_round593.py'),'--job',str(folder/'job.json')],cwd=R,env=env,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
 result.append(dict(job=folder.name,pid=child.pid,valid_retained=sum(bool(r.get('valid')) for r in json.loads((folder/'manifest.json').read_text())['rows'])))
(P/'environment_repair607/near_complete_roll608.json').write_text(json.dumps(dict(at=time.time(),jobs=result),indent=2));print(json.dumps(result))
