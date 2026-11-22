"""Independent deadline enforcement and complete per-seed result snapshots."""
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time

from scripts.run_fcd_12h_round615 import D,P,R,PY,report
from scripts.queue_evidence_round593 import read,write,alive


def stop_registered(reason):
    jobs=read(D/'registration.json').get('jobs',[])
    states=[Path(j['folder'])/'supervisor.json' for j in jobs]
    states += [D/'controller_supervisor.json',D/'local_model_supervisor.json',P/'primary_first_20261116/queue_supervisor.json']
    stopped=[]
    for state in states:
        pid=read(state).get('supervisor_pid',0)
        if alive(pid):
            try:
                os.kill(pid,signal.SIGTERM);stopped.append(pid)
            except ProcessLookupError:
                pass
    write(D/'independent_deadline_cleanup.json',dict(at=time.time(),reason=reason,stopped=stopped))


def snapshot(final=False):
    from scripts.assess_automation_tuning_round493 import outcomes
    from scripts.queue_paper_gaps_round579 import progress
    jobs=read(D/'registration.json')['jobs']
    status=read(D/'status.json')
    counts={r['id']:r['completed'] for r in status.get('jobs',[])}
    if final:
        counts={j['id']:len(outcomes(Path(j['folder']))) if j['benchmark']=='automationbench' else progress(j) for j in jobs}
    report(jobs,counts,read(D/'decisions.json'),final=final,
           output='final_validation.json' if final else 'detailed_results.json')


def main():
    with (D/'monitor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=read(D/'window.json')['deadline_epoch']
        last_snapshot=0
        restarts=0
        while time.time()<deadline and not (D/'finished.json').exists():
            if time.time()-last_snapshot>=600:
                try:
                    snapshot()
                except Exception as error:
                    write(D/'monitor_analysis_error.json',dict(at=time.time(),error=repr(error)))
                last_snapshot=time.time()
            state=read(D/'controller_supervisor.json')
            if not alive(state.get('supervisor_pid',0)) and not (D/'finished.json').exists() and restarts<2:
                env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
                with (D/'controller.log').open('ab') as log:
                    subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(D/'controller_supervisor.json'),'--',str(PY),'-u',str(R/'scripts/run_fcd_12h_round615.py')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
                restarts+=1
            write(D/'monitor_status.json',dict(at=time.time(),deadline_epoch=deadline,controller_restarts=restarts))
            time.sleep(min(30,max(0,deadline-time.time())))
        stop_registered('deadline' if time.time()>=deadline else 'campaign_finished')
        time.sleep(30)
        snapshot(final=True)
        write(D/'monitor_finished.json',dict(at=time.time(),controller_restarts=restarts))


if __name__=='__main__':
    main()
