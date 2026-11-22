"""Complete all four frozen samplers, retaining running pilots and every valid outcome."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

R=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(R))
from scripts.assess_automation_tuning_round493 import outcomes
from scripts.queue_automation_round567 import compare,controls

D=R/'artifacts/qwen36_automation_full_round571_20261110'
OLD=R/'artifacts/qwen36_automation_tuning_round567_20261110'
PY=R/'artifacts/clawarena_team_env_round305/bin/python'

def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix('.tmp571');q.write_text(json.dumps(x,indent=2));q.replace(p)

def prepare():
    if (D/'registration.json').exists():return read(D/'registration.json')
    reg=read(OLD/'registration.json');jobs=[]
    for i,(variant,recipe) in enumerate(reg['recipes'].items()):
        prior=[Path(j['folder']) for j in reg['jobs'] if j['variant']==variant and outcomes(Path(j['folder']))]
        pilot=OLD/'jobs'/variant/'pilot'
        if pilot not in prior:prior.insert(0,pilot)
        reserved=set()
        for p in prior:reserved.update(read(p/'job.json')['tasks'])
        template=read(pilot/'job.json');tasks=[t for t in template['seed_tasks'] if t not in reserved]
        folder=D/'jobs'/variant;folder.mkdir(parents=True,exist_ok=True)
        job=dict(template,id='qwen36_auto_full571_'+variant,folder=str(folder),tasks=tasks,
                 port=47100+i,concurrency=3,full_roster571=True,automation_physical_cap571=12)
        write(folder/'job.json',job)
        assert len(reserved|set(tasks))==600 and not reserved&set(tasks)
        jobs.append(dict(variant=variant,folder=str(folder),spec=str(folder/'job.json'),
                         prior_sources=[str(p) for p in prior],new_tasks=len(tasks),planned=600))
    result=dict(at=time.time(),model=template['model'],seed=111,recipes=reg['recipes'],jobs=jobs,
        protocol='User requested full600 for all four frozen configurations, without improvement gates. '
        'Keep ongoing pilot tasks and every first-valid outcome including zero. New batches are disjoint '
        'from all reserved pilot tasks. Same prompts, API tools, max50 steps, token budget and canonical '
        'seed mapping. Four new batches at3 evaluation workers each; model request cap12 within existing '
        'shared Skills cap. Existing Base600 reused; no automatic manuscript replacement.')
    write(D/'registration.json',result)
    write(OLD/'full_roster_override571.json',dict(at=time.time(),campaign=str(D),registration=str(D/'registration.json'),
        instruction='Complete all four configurations on full600; original pilot workers keep running. Subsequent gated phases delegate to this campaign.'))
    return result

def main():
    D.mkdir(parents=True,exist_ok=True)
    with (D/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reg=prepare();children={};starts={};last_exit={};fixed=controls()
        env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
        env.update(PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL')
        def launch(j):
            p=Path(j['folder'])
            with (p/'runner.log').open('ab') as log:
                children[j['variant']]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),
                    '--state',str(p/'supervisor.json'),'--',str(PY),str(R/'scripts/run_automation_round567.py'),
                    '--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
            starts[j['variant']]=starts.get(j['variant'],0)+1
        for j in reg['jobs']:
            if not (Path(j['folder'])/'queue_stop.json').exists():launch(j)
        while True:
            for variant,child in list(children.items()):
                if child.poll() is not None:
                    last_exit[variant]=child.returncode;child.wait();del children[variant]
            rows=[]
            for j in reg['jobs']:
                if (Path(j['folder'])/'queue_stop.json').exists():continue
                folder=Path(j['folder']);combined={}
                for p in [*map(Path,j['prior_sources']),folder]:
                    for task,value in outcomes(p).items():combined.setdefault(task,value)
                tasks=read(folder/'job.json')['seed_tasks'];remaining=outcomes(folder)
                if len(remaining)<j['new_tasks'] and j['variant'] not in children and starts.get(j['variant'],0)<3:
                    launch(j)
                rows.append(dict(variant=j['variant'],completed=len(combined),planned=600,
                    new_batch_completed=len(remaining),new_batch_planned=j['new_tasks'],
                    mean_reward=sum(v['score'] for v in combined.values())/len(combined) if combined else None,
                    passed=sum(v['score']==1 for v in combined.values()),
                    comparisons={k:compare(combined,v,tasks) for k,v in fixed.items()},
                    attempts=starts.get(j['variant'],0),last_exit=last_exit.get(j['variant'])))
            complete=all(j['completed']==600 for j in rows)
            phase='complete' if complete else 'running' if children else 'waiting_for_pilots_or_infrastructure'
            write(D/'status.json',dict(at=time.time(),phase=phase,active={k:p.pid for k,p in children.items()},
                jobs=rows,total_completed=sum(j['completed'] for j in rows),total_planned=sum(j['planned'] for j in rows),
                skills_jobs_stopped=False))
            if complete:break
            if not children and any(j['new_batch_completed']<j['new_batch_planned'] for j in rows):break
            time.sleep(20)
        for child in children.values():child.wait()

if __name__=='__main__':main()
