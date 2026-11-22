"""Maintain full-roster parameter candidates without reusing scores across arms."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

R = Path('/cpfs01/pnx/power_agent')
D = R/'artifacts/qwen35_claw_auto_followup_round591_20261113'
PY = R/'artifacts/clawarena_team_env_round305/bin/python'


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def write(value):
    p = D/'status.json'
    t = p.with_name(p.name+f'.tmp-{os.getpid()}')
    t.write_text(json.dumps(value,indent=2))
    t.replace(p)


def main():
    from scripts.assess_automation_tuning_round493 import outcomes
    from scripts.queue_paper_gaps_round579 import progress
    jobs = read(D/'registration.json')['jobs']
    def count(j):
        return len(outcomes(Path(j['folder']))) if j['benchmark']=='automationbench' else progress(j)
    env = {k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    env.update(PYTHONPATH=str(R), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', AGENTBAY_LOG_LEVEL='CRITICAL')
    children = {};starts = {};retry_after = {}
    with (D/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for name,p in list(children.items()):
                if p.poll() is not None:
                    p.wait();del children[name];retry_after[name]=time.time()+30
            pool = read(D/'pool/status.json')
            ready = sum(x.get('ready',False) for u,x in pool.get('nodes',{}).items() if '127.0.0.1' not in u)
            rows = []
            # Interleave benchmarks so each gets spare capacity in the first wave.
            ordered = sorted(jobs,key=lambda j:(jobs.index(j)%4, j['benchmark']=='automationbench'))
            for j in ordered:
                name=j['id'];n=count(j)
                phase='complete' if n>=j['planned'] else 'running' if name in children else 'queued'
                if (phase=='queued' and len(children)<(4 if ready else 1)
                    and starts.get(name,0)<3 and time.time()>=retry_after.get(name,0)
                    and pool):
                    from scripts.priority_replica_pool_round591 import local_priority_pending
                    if ready or not local_priority_pending():
                        f=Path(j['folder'])
                        runner='run_paper_gap_job_round579.py' if j['benchmark']=='clawarena_audio' else 'run_experiment_job_round509.py'
                        with (f/'dispatch.log').open('ab') as log:
                            children[name]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),
                                '--state',str(f/'supervisor.json'),'--',str(PY),str(R/'scripts'/runner),'--job',j['spec']],
                                cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
                        starts[name]=starts.get(name,0)+1;phase='running'
                if phase=='queued' and starts.get(name,0)>=3:phase='needs_attention'
                rows.append(dict(id=name,benchmark=j['benchmark'],completed=n,planned=j['planned'],phase=phase,starts=starts.get(name,0)))
            write(dict(at=time.time(),remote_ready=ready,mode='remote_spare_capacity' if ready else 'local_fallback_queued',jobs=rows))
            if all(x['phase'] in ('complete','needs_attention') for x in rows):
                break
            time.sleep(15)


if __name__ == '__main__':
    main()
