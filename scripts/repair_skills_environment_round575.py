"""Own missing-only Skills recovery while preserving remote trials and valid results."""
import fcntl,json,os,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/skills_environment_repair_round575_20261112';S=R/'artifacts/qwen36_skills_phase_round560_20261110';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
ARMS=('mild_fcd','mild_static','local_fast_mild_fcd','local_fast_mild_static')
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def main():
 env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
 env.update(PYTHONPATH=str(R),PYTHONUNBUFFERED='1',AGENTBAY_LOG_LEVEL='CRITICAL',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 children={};last_start={};deadline=time.time()+48*3600
 while time.time()<deadline:
  rows=[]
  for arm in ARMS:
   p=S/arm/'remaining';manifest=read(p/'manifest.json').get('rows',[])
   valid=sum(bool(x.get('valid')) and x.get('reward') is not None for x in manifest)
   child=children.get(arm)
   if valid<len(manifest) and (child is None or child.poll() is not None) and time.time()-last_start.get(arm,0)>30:
    with (p/'coordinator.lock').open('a') as lock:
     try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:pass
     else:
      with (p/'environment_repair575.log').open('ab') as log:
       children[arm]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(p/'environment_repair_supervisor575.json'),'--',str(PY),str(R/'scripts/run_experiment_job_round509.py'),'--job',str(p/'job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
      last_start[arm]=time.time()
   progress=read(p/'progress.json')
   rows.append(dict(arm=arm,valid=valid,planned=len(manifest),counts=progress.get('counts'),workers=progress.get('workers'),controller_pid=progress.get('controller_pid'),progress_at=progress.get('at')))
  state=dict(at=time.time(),phase='complete' if all(x['valid']==x['planned'] for x in rows) else 'running',jobs=rows,valid=sum(x['valid'] for x in rows),planned=sum(x['planned'] for x in rows))
  temp=D/'status.tmp';temp.write_text(json.dumps(state,indent=2));temp.replace(D/'status.json')
  if state['phase']=='complete':break
  time.sleep(30)
 for child in children.values():child.wait()
if __name__=='__main__':main()
