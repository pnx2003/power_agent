"""Serialize VM creation across cohorts; running VMs do not hold this gate."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import time

STATE=Path('/cpfs01/pnx/power_agent/artifacts/progress_confirmation_round375_20261025/agentbay_launch_round377.json')


@contextmanager
def launch_slot(interval=3.):
    with STATE.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        previous=json.loads(STATE.read_text()) if STATE.exists() else {}
        delay=previous.get('started_at',0)+interval-time.time()
        if delay>0:time.sleep(delay)
        temporary=STATE.with_name(STATE.name+'.tmp-'+str(os.getpid())+'-'+str(time.time_ns()))
        temporary.write_text(json.dumps(dict(started_at=time.time(),owner_pid=os.getpid()))+'\n')
        temporary.replace(STATE)
        yield


def record(folder,worker,attempt,success,message):
    with (Path(folder)/f'allocation_{worker}.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(at=time.time(),attempt=attempt,success=success,message=message))+'\n')
