"""Run the matched Claw static control on the existing remote replica pool."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

R = Path('/cpfs01/pnx/power_agent')
D = R/'artifacts/qwen35_matched_static_claw_round590_20261113'
F = D/'claw_matched_static'
PY = R/'artifacts/clawarena_team_env_round305/bin/python'


def write(**value):
    temporary = D/f'status.{os.getpid()}.tmp'
    temporary.write_text(json.dumps(dict(at=time.time(), **value), indent=2))
    temporary.replace(D/'status.json')


def main():
    from scripts.queue_paper_gaps_round579 import healthy, progress
    item = dict(id='claw_matched_static590', benchmark='clawarena_audio', folder=str(F), planned=40)
    with (D/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not healthy('http://127.0.0.1:18618'):
            write(phase='waiting_for_remote_pool', completed=0, planned=40, concurrency=12)
            time.sleep(10)
        env = {k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
        env.update(PYTHONPATH=str(R), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', AGENTBAY_LOG_LEVEL='CRITICAL')
        for attempt in range(3):
            if progress(item) >= 40:
                break
            with (F/'dispatch.log').open('ab') as log:
                child = subprocess.Popen([str(PY), str(R/'scripts/process_supervisor_round457.py'),
                    '--state', str(F/'supervisor.json'), '--', str(PY),
                    str(R/'scripts/run_paper_gap_job_round579.py'), '--job', str(F/'job.json')],
                    cwd=R, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
            while child.poll() is None:
                write(phase='running', completed=progress(item), planned=40, concurrency=12,
                      supervisor_pid=child.pid, starts=attempt+1)
                time.sleep(10)
            child.wait()
        n = progress(item)
        write(phase='finished' if n>=40 else 'needs_attention', completed=n, planned=40, concurrency=12)


if __name__ == '__main__':
    main()
