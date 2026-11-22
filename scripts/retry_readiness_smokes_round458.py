"""Retry the four pre-rollout gateway startups affected by serial health checks."""
import fcntl
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.queue_skills_tuning_round416 import read,write,environment
RUN=ROOT/'artifacts/paper_skills_round458_20261101'


def main():
    names=read(RUN/'readiness_retry.json')['jobs'];specs=read(RUN/'baseline/smoke_registration.json')['jobs']
    env=environment();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKIO_WORKER_THREADS='1')
    children={}
    for name in names:
        spec=next(j for j in specs if j['id']==name);folder=Path(spec['folder'])
        for _ in range(100):
            with (folder/'coordinator.lock').open('a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                except BlockingIOError:time.sleep(.2)
        with (folder/'readiness_retry.log').open('a') as log:
            children[name]=subprocess.Popen([str(ROOT/'.venvs/paper_baselines_round401/bin/python'),'-u',
                str(ROOT/'scripts/run_paper_repair_round458.py'),'--job',spec['spec']],cwd=ROOT,env=env,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    while children:
        state={name:dict(pid=child.pid,exit_code=child.poll()) for name,child in children.items()}
        write(RUN/'readiness_retry_status.json',dict(at=time.time(),jobs=state))
        children={name:child for name,child in children.items() if child.poll() is None}
        if children:time.sleep(5)


if __name__=='__main__':main()
