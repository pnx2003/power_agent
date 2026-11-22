"""Overlap queued Claw ablation with the three Skills groups already on189."""
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import queue_main_ablation_round404 as shared


def main():
    directory=shared.RUN/'node189'
    with (directory/'extra_claw_round411.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        plan=shared.prepare()
        job=next(j for j in plan['jobs'] if j['id']=='clawarena_ablate_claw_no_error_trigger404_s111')
        child=None
        while True:
            if shared.complete(job):
                shared.write(directory/'extra_claw_round411.json',dict(at=time.time(),host=socket.gethostname(),
                    pid=os.getpid(),phase='finished',job=job['id']));return
            health=shared.model_state('http://127.0.0.1:18600')
            if child is not None and child.poll() is not None:child=None
            if child is None and health['ready'] and not shared.job_busy(job):
                command=shared.command(job,'http://127.0.0.1:18600')
                command[command.index('--concurrency')+1]='6'
                with (directory/'logs/extra_claw_round411.log').open('a') as log:
                    child=subprocess.Popen(command,cwd=ROOT,env=shared.environment('node189'),
                        stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
            shared.write(directory/'extra_claw_round411.json',dict(at=time.time(),host=socket.gethostname(),
                pid=os.getpid(),phase='running' if child else 'waiting',job=job['id'],
                child_pid=child.pid if child else None,physical_request_cap=12,model=health))
            time.sleep(20)


if __name__=='__main__':main()
