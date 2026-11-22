"""Restart the experiment's local Qwen service after a server-process exit."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

ROOT=Path('/cpfs01/pnx/power_agent')
D=ROOT/'artifacts/local_qwen35_guard_round338_20261023'


def write(value):
    value['at']=datetime.now(timezone.utc).isoformat()
    p=D/'status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)


def main():
    D.mkdir(exist_ok=True)
    lock=(D/'serve.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env=dict(os.environ,MODEL_PORT='18610',MODEL_MEM_FRACTION='0.68',CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK='0')
    attempt=0;child=None
    try:
        while True:
            attempt+=1
            path=D/f'server_{attempt:03d}.log'
            with path.open('a') as log:
                child=subprocess.Popen(['bash',str(ROOT/'scripts/serve_qwen35_8gpu_local.sh')],cwd=ROOT,env=env,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(dict(phase='process_running',guard_pid=os.getpid(),server_pid=child.pid,attempt=attempt,port=18610,log=str(path)))
            code=child.wait()
            write(dict(phase='restart_backoff',guard_pid=os.getpid(),server_pid=child.pid,attempt=attempt,exit_code=code,log=str(path),retry_seconds=60))
            time.sleep(60)
    finally:
        if child is not None and child.poll() is None:child.terminate()


if __name__=='__main__':main()
