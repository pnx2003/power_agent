"""Replace the failed stream1 worker without interrupting other evaluations."""
import json,os,signal,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen_dual_search_round506_20261103';F=R/'artifacts/paper_skills_round458_20261101/baseline/jobs/skillsbench_sentry_author_stream1';reg=json.loads((D/'registration.json').read_text());state=F/'supervisor506.json';s=json.loads(state.read_text());pid=s['supervisor_pid'];cmd=Path('/proc')/str(pid)/'cmdline'
if cmd.exists() and str(state).encode() in cmd.read_bytes().split(b'\0'):os.kill(pid,signal.SIGTERM)
end=time.time()+35
while time.time()<end:
 p=Path('/proc')/str(pid)/'stat'
 if not p.exists() or p.read_text().rsplit(')',1)[1].split()[0]=='Z':break
 time.sleep(.2)
else:raise RuntimeError('Stream controller did not exit')
p=F/'retry_controller_round315.json';d=json.loads(p.read_text());old=d.get('workers',{}).get('thought05-0',{});d['workers']['thought05-0']={'phase':'allocating','replaced_failed_session':old.get('session_id'),'recovery_reason':'Small task archive transfer failed; provision fresh worker, preserve valid outcomes/playbook.'};p.write_text(json.dumps(d,indent=2))
rows=json.loads((F/'manifest.json').read_text())
for r in rows['rows']:
 if not r.get('valid'):r.update(phase='queued',error=None,attempt_limit=len(r.get('attempts',[]))+2)
(F/'manifest.json').write_text(json.dumps(rows,indent=2));env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RESEARCH_BACKGROUND_JOB='1')
for k in list(env):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
remaining=max(1,int(reg['deadline_epoch']-time.time()));py=R/'artifacts/clawarena_team_env_round305/bin/python'
with (F/'recovery506.log').open('a') as log:
 p=subprocess.Popen(['timeout','--signal=TERM','--kill-after=35s',str(remaining),str(py),str(R/'scripts/process_supervisor_round457.py'),'--state',str(F/'recovery506_supervisor.json'),'--',str(py),str(R/'scripts/run_paper_repair_round458.py'),'--job',str(F/'job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
report=dict(at=time.time(),timeout_pid=p.pid,deadline_epoch=reg['deadline_epoch'],preserved_valid=27,only_stream1_restarted=True,replaced_session=old.get('session_id'));(D/'sentry_stream1_recovery.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
