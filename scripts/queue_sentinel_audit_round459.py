"""Run matched multi-question smoke arms before admitting the corrected full arm."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.queue_skills_tuning_round416 import read,write,environment
RUN=ROOT/'artifacts/sentinel_audit_round459_20261101'
PY=ROOT/'.venvs/paper_baselines_round401/bin/python'
def main():
    jobs=read(RUN/'plan.json')['jobs'];env=environment();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',TOKIO_WORKER_THREADS='1')
    children={};started=set();exits={}
    while True:
        for name,child in list(children.items()):
            if child.poll() is not None:exits[name]=child.returncode;del children[name]
        def done(job):
            d=read(Path(job['folder'])/'status.json')
            return d.get('phase')=='finished' and d.get('completed_units',0)>=len(read(Path(job['spec']))['tasks'])
        for j in jobs:
            if j['name'] in started or done(j):continue
            if j['name']=='sentinel_full' and not all(done(x) for x in jobs if 'smoke' in x['name']):continue
            with (RUN/(j['name']+'.log')).open('a') as log:
                child=subprocess.Popen([str(PY),'-u',str(ROOT/'scripts/run_paper_repair_round458.py'),'--job',j['spec']],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
            children[j['name']]=child;started.add(j['name'])
        write(RUN/'status.json',dict(at=time.time(),pid=os.getpid(),active={n:p.pid for n,p in children.items()},exits=exits,completed=[j['name'] for j in jobs if done(j)],full_gate='Both fresh multi-question smoke arms complete.'))
        if not children and len(started)==len(jobs):break
        if not children and any(code for code in exits.values()):break
        time.sleep(15)
if __name__=='__main__':main()
