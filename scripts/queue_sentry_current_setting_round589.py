"""Queue an independent full Sentry repeat on the current local Qwen service."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

R = Path('/cpfs01/pnx/power_agent')
A = R/'artifacts'
D = A/'qwen35_sentry_current_setting_round589_20261113'
F = D/'automation_sentry'
PY = R/'artifacts/clawarena_team_env_round305/bin/python'


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def write(value):
    temporary = D/f'status.{os.getpid()}.tmp'
    temporary.write_text(json.dumps(dict(at=time.time(), **value), indent=2))
    temporary.replace(D/'status.json')


def main():
    from scripts.assess_automation_tuning_round493 import outcomes
    with (D/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            waiting = []
            if read(A/'qwen35_latest_transfer_round578_20261112/status.json').get('phase') not in ('complete', 'needs_attention'):
                waiting.append('current_main_automation')
            if len(outcomes(A/'automation_same_task_audit_round588_20261113/local')) < 3:
                waiting.append('local_paired_audit')
            if not (A/'infrastructure_repair_round588_20261113/proxy_disconnect_deployed.json').exists():
                waiting.append('local_proxy_fix_deployment')
            if not waiting:
                break
            write(dict(phase='queued', waiting_for=waiting, completed=0, planned=600, concurrency=12))
            time.sleep(10)
        env = {k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
        env.update(PYTHONPATH=str(R), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', AGENTBAY_LOG_LEVEL='CRITICAL')
        for attempt in range(3):
            if len(outcomes(F)) == 600:
                break
            with (F/'dispatch.log').open('ab') as log:
                child = subprocess.Popen([str(PY), str(R/'scripts/process_supervisor_round457.py'),
                    '--state', str(F/'supervisor.json'), '--', str(PY),
                    str(R/'scripts/run_experiment_job_round509.py'), '--job', str(F/'job.json')],
                    cwd=R, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
            while child.poll() is None:
                values = outcomes(F)
                write(dict(phase='running', completed=len(values), planned=600, concurrency=12,
                    mean=sum(x['score'] for x in values.values())/len(values) if values else None,
                    supervisor_pid=child.pid, starts=attempt+1))
                time.sleep(10)
            child.wait()
        values = outcomes(F)
        write(dict(phase='finished' if len(values)==600 else 'needs_attention', completed=len(values),
            planned=600, concurrency=12, mean=sum(x['score'] for x in values.values())/len(values) if values else None))


if __name__ == '__main__':
    main()
