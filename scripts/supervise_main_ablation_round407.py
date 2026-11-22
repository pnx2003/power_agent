"""Restart an interrupted coordinator; its detached trial runner is adopted."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--role',choices=['local','node189'],required=True)
    parser.add_argument('--endpoint',default='http://127.0.0.1:18600');args=parser.parse_args()
    directory=ROOT/'artifacts/main_ablation_round404_20261027'/args.role
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'supervisor.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:print('Supervisor already running.',flush=True);return
        # Replace only the old coordinator on this host. Detached trial actors
        # keep running and the new coordinator adopts their runner.
        status=directory/'status.json'
        if status.exists():
            old=json.loads(status.read_text());pid=old.get('pid')
            if old.get('host')==socket.gethostname() and pid:
                try:
                    argv=Path(f'/proc/{pid}/cmdline').read_bytes()
                    if b'/queue_main_ablation_round404.py' in argv:os.kill(pid,signal.SIGTERM)
                except (FileNotFoundError,ProcessLookupError):pass
        time.sleep(2)
        stopping=False;child=None
        def stop(*_):
            nonlocal stopping
            stopping=True
            if child and child.poll() is None:child.terminate()
        signal.signal(signal.SIGTERM,stop)
        while not stopping:
            with (directory/'queue.log').open('a') as log:
                child=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/queue_main_ablation_round404.py'),
                    '--role',args.role,'--endpoint',args.endpoint],cwd=ROOT,stdout=log,stderr=log,
                    stdin=subprocess.DEVNULL,start_new_session=True)
            (directory/'supervisor.json').write_text(json.dumps(dict(pid=os.getpid(),host=socket.gethostname(),
                child_pid=child.pid,at=time.time())))
            code=child.wait()
            phase=json.loads(status.read_text()).get('phase') if status.exists() else None
            if code==0 and phase=='finished':return
            print('Coordinator exited; retrying in 10 seconds:',code,flush=True)
            if not stopping:time.sleep(10)

if __name__=='__main__':main()
