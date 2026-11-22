"""Run on the target machine; detach its queue from the login connection."""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
import socket
import sys
import time

R = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(R))
from scripts.independent_resume_round629 import D, NODES, PY, alive, launch, read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--node',required=True,choices=NODES)
    parser.add_argument('--reload-manager',action='store_true')
    parser.add_argument('--task-slots',type=int,choices=range(8,17))
    args = parser.parse_args()
    folder = D/'nodes'/args.node
    queue = read(folder/'queue.json')
    if not queue:
        raise RuntimeError('Prepared queue is missing on this machine')
    previous = read(folder/'manager_supervisor.json')
    if args.task_slots is not None:
        (folder/'tuning.json').write_text(json.dumps(dict(task_slots=args.task_slots,at=time.time()))+'\n')
    if args.reload_manager and alive(previous) and previous.get('exit_code') is None:
        # Reparent the existing independently sessioned task supervisors to PID 1.
        # Replace only the queue controller; its replacement adopts those tasks.
        old_workers = read(folder/'status.json').get('active',{})
        os.kill(previous['supervisor_pid'],signal.SIGKILL)
        os.kill(previous['child_pid'],signal.SIGKILL)
        (folder/'manager_reload.json').write_text(json.dumps(dict(at=time.time(),
            old_manager_pid=previous['child_pid'],old_supervisor_pid=previous['supervisor_pid'],
            retained_workers={k:v['supervisor_pid'] for k,v in old_workers.items()}),indent=2)+'\n')
        previous = {}
    if alive(previous) and previous.get('exit_code') is None:
        print(json.dumps(dict(node=args.node,already_running=True,supervisor_pid=previous['supervisor_pid'])))
        return
    process = launch(args.node,folder/'manager_supervisor.json',
        [PY,R/'scripts/independent_resume_round629.py','--node',args.node],folder/'manager.log')
    result = dict(at=time.time(),node=args.node,host=socket.gethostname(),
        supervisor_pid=process.pid,launcher_pid=os.getpid(),
        detached_session=True,python=str(PY),
        cpu_limits=list(resource.getrlimit(resource.RLIMIT_CPU)),
        address_space_limits=list(resource.getrlimit(resource.RLIMIT_AS)))
    (folder/'launch.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
