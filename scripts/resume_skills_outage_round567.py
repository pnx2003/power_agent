"""Fill infrastructure failures after existing Skills workers finish; keep valid scores."""
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

R=Path('/cpfs01/pnx/power_agent')
D=R/'artifacts/qwen36_automation_tuning_round567_20261110'
S=R/'artifacts/qwen36_skills_phase_round560_20261110'
PY=R/'artifacts/clawarena_team_env_round305/bin/python'

def main():
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    env.update(PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL')
    folders=[S/n/'remaining' for n in ('mild_fcd','mild_static','local_fast_mild_fcd','local_fast_mild_static')]
    attempts={str(p):0 for p in folders};children={};deadline=time.time()+24*3600
    while time.time()<deadline:
        done=[]
        for p in folders:
            rows=json.loads((p/'manifest.json').read_text())['rows']
            if all(r.get('valid') and r.get('reward') is not None for r in rows):
                done.append(str(p));continue
            if str(p) in children and children[str(p)].poll() is None:
                continue
            if attempts[str(p)]>=2:
                continue
            with (p/'coordinator.lock').open('a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
            with (p/'outage_resume567.log').open('ab') as log:
                children[str(p)]=subprocess.Popen([str(PY),str(R/'scripts/run_experiment_job_round509.py'),'--job',str(p/'job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
            attempts[str(p)]+=1
        value=dict(at=time.time(),completed=done,attempts=attempts,active={p:c.pid for p,c in children.items() if c.poll() is None},reason='Missing request slot directory and remote CUDA OOM; only invalid infrastructure outcomes may resume.')
        q=D/'skills_outage_resume.tmp';q.write_text(json.dumps(value,indent=2));q.replace(D/'skills_outage_resume.json')
        if len(done)==len(folders):break
        if all(str(p) in done or (attempts[str(p)]>=2 and (str(p) not in children or children[str(p)].poll() is not None)) for p in folders):break
        time.sleep(30)
    for child in children.values():child.wait()

if __name__=='__main__':main()
