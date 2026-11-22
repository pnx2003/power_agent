"""Keep the registered campaign pending through model outages; resume valid work."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

for _key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
    os.environ.pop(_key,None)

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign

D=campaign.D


def ready_states():
    paths=list(campaign.SKILLS.glob('backend_readiness*.json'))+[D/'backend_readiness_local_round332.json']
    backends=[]
    for path in paths:
        if not path.exists():continue
        state=json.loads(path.read_text())
        if state.get('phase')=='ready' and time.time()-state['checked_at_epoch']<150:
            backends.append(state['backend'])
    return sorted(set(backends))


def reopen_incomplete(plan):
    """Preserve every completed job and archive only incomplete control records."""
    stamp=time.time_ns()
    archived=[]
    for job in plan['jobs']:
        folder=D/'jobs'/job['id']
        terminal=folder/'terminal.json'
        if not terminal.exists():continue
        result=json.loads(terminal.read_text())
        if campaign.job_finished(folder,job):continue
        history=folder/'recovery_round332'
        history.mkdir(exist_ok=True)
        terminal.rename(history/f'terminal_{stamp}.json')
        archived.append(job['id'])
    terminal=D/'terminal.json'
    if terminal.exists():
        terminal.rename(D/f'terminal_before_recovery_{stamp}.json')
    return archived


def main():
    lock=(D/'supervisor_round332.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # Prevent two controllers sharing a gateway and exceeding backend capacity.
    campaign_lock=(D/'campaign.lock').open('a')
    fcntl.flock(campaign_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fcntl.flock(campaign_lock,fcntl.LOCK_UN)
    with (D/'local_watcher_round332.log').open('a') as log:
        watcher=subprocess.Popen([str(campaign.PYTHON),'-u',str(ROOT/'scripts/watch_skillsbench_139_model_round310.py'),
            '--host','127.0.0.1','--state-file',str(D/'backend_readiness_local_round332.json')],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    child=None
    attempts=0
    next_launch=0
    try:
        while True:
            plan=campaign.prepare()
            finished=[]
            for job in plan['jobs']:
                path=D/'jobs'/job['id']/'terminal.json'
                if campaign.job_finished(D/'jobs'/job['id'],job):finished.append(job['id'])
            if len(finished)==len(plan['jobs']):break
            if child is not None and child.poll() is not None:
                campaign.write(D/f'supervisor_exit_{attempts:03d}_round332.json',dict(at=campaign.now(),pid=child.pid,exit_code=child.returncode))
                child=None
                next_launch=time.monotonic()+60
            candidates=ready_states()
            # Recheck a ready service before committing to a new gateway startup.
            available=[]
            if child is None:
                with campaign.httpx.Client(trust_env=False,timeout=3) as client:
                    for backend in candidates:
                        try:
                            response=client.get(backend+'/model_info');response.raise_for_status()
                            available.append(backend)
                        except campaign.httpx.HTTPError:pass
            if child is None and available and time.monotonic()>=next_launch:
                archived=reopen_incomplete(plan)
                attempts+=1
                with (D/'controller.log').open('a') as log:
                    child=subprocess.Popen([str(campaign.PYTHON),'-u',str(ROOT/'scripts/run_research_supplement_round326.py')],
                        cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                campaign.write(D/f'supervisor_launch_{attempts:03d}_round332.json',dict(at=campaign.now(),pid=child.pid,
                    ready_backends=available,reopened_jobs=archived,completed_jobs_preserved=finished))
            status=dict(at=campaign.now(),pid=os.getpid(),phase='running' if child else 'waiting_for_backends',
                controller_pid=child.pid if child else None,completed_jobs=len(finished),planned_jobs=len(plan['jobs']),
                ready_backends=candidates,local_watcher_pid=watcher.pid,attempts=attempts,
                per_backend_concurrency=8,unknown_not_zero=True)
            campaign.write(D/'supervisor_round332.json',status)
            if child is None:
                campaign.write(D/'progress.json',status)
                campaign.write(ROOT/'artifacts/research_supplement_current_run.json',dict(status,directory=str(D)))
            time.sleep(30)
        campaign.write(D/'supervisor_round332.json',dict(at=campaign.now(),phase='finished',planned_jobs=len(plan['jobs'])))
    finally:
        watcher.terminate()
        if child is not None and child.poll() is None:child.terminate()


if __name__=='__main__':main()
