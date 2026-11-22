"""Fill free endpoint slots from the next tuning batch while a prior tail runs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign
from scripts import run_terminal_research_round335 as terminal
from scripts.shared_endpoint_actor_reservations import snapshot,process_live

R=campaign.D
STATE=R/'rolling_terminal_state_round347.json'


def worker(job_id):
    plan=json.loads((R/'plan.json').read_text());job=next(j for j in plan['jobs'] if j['id']==job_id)
    assert job['benchmark']=='terminalbench' and job['policy'].startswith('method')
    folder=R/'jobs'/job_id;folder.mkdir(exist_ok=True,parents=True)
    campaign.write(folder/'job.json',job)
    shutil.copyfile(R/'inventory.json',folder/'inventory.json')
    env=campaign.environment(folder)
    env.update(RESEARCH_BACKGROUND_JOB='1',LITELLM_LOCAL_MODEL_COST_MAP='True')
    status=dict(pid=os.getpid(),phase='running',job=job_id,policy=job['policy'],benchmark='terminalbench',
                planned_units=len(job['tasks']),completed_units=0,per_backend_concurrency=8,rolling_worker=True)
    campaign.write(folder/'rolling_execution_round347.json',dict(started_at=campaign.now(),pid=os.getpid()))
    try:
        result=terminal.run_job(folder,job,env,status)
        campaign.write(folder/'rolling_terminal_round347.json',dict(at=campaign.now(),**result))
    except Exception as exc:
        campaign.write(folder/'rolling_terminal_round347.json',dict(at=campaign.now(),phase='failed',error=repr(exc)))
        raise


def finished(job_id):
    p=R/'jobs'/job_id/'terminal.json'
    if not p.exists():return False
    result=json.loads(p.read_text())
    plan=json.loads((R/'plan.json').read_text())
    job=next(j for j in plan['jobs'] if j['id']==job_id)
    return result.get('phase')=='finished' and result.get('completed_units',0)>=len(job['tasks'])


def coordinate():
    with (R/'rolling_terminal_round347.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        children={}
        class AdoptedWorker:
            def __init__(self,pid):self.pid=pid
            def poll(self):return None if process_live(self.pid) else 0
        while True:
            plan=json.loads((R/'plan.json').read_text())
            priority=plan['terminal_priority_round345']['priority']
            progress=json.loads((R/'progress.json').read_text())
            primary=progress.get('job')
            for job_id,child in list(children.items()):
                if child.poll() is not None:del children[job_id]
            for job_id in priority:
                p=R/'jobs'/job_id/'rolling_execution_round347.json'
                if job_id not in children and p.exists():
                    owner=json.loads(p.read_text())['pid']
                    if process_live(owner):children[job_id]=AdoptedWorker(owner)
            active=set(children)
            if primary in priority and not finished(primary):active.add(primary)
            window=plan.get('native_pipeline_round348',{}).get('parallel_batches',2)
            # Native request slots allow later environments to prepare without
            # holding a GPU slot. Legacy batches retain their conservative slots.
            for job_id in priority:
                if len(active)>=window:break
                if job_id in active or finished(job_id):continue
                fail=R/'jobs'/job_id/'rolling_terminal_round347.json'
                if fail.exists() and json.loads(fail.read_text())['phase']!='finished':continue
                folder=R/'jobs'/job_id;folder.mkdir(exist_ok=True,parents=True)
                env=campaign.environment(folder);env['LITELLM_LOCAL_MODEL_COST_MAP']='True'
                with (folder/'rolling_worker_round347.log').open('a') as log:
                    child=subprocess.Popen([str(terminal.TB_PYTHON),str(Path(__file__).resolve()),'--job',job_id],
                        cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                children[job_id]=child;active.add(job_id)
            registry=snapshot()
            slots={}
            for entry in registry['reservations']:
                slots[entry['endpoint']]=slots.get(entry['endpoint'],0)+entry['slots']
            scores={}
            for job_id in priority:
                p=R/'jobs'/job_id/'terminal_scores.json'
                if p.exists():
                    data=json.loads(p.read_text());scores[job_id]={k:data[k] for k in ['valid','passed','planned']}
                    scores[job_id]['current_segment_planned']=data['planned']
                    scores[job_id]['planned']=len(next(j for j in plan['jobs'] if j['id']==job_id)['tasks'])
            done=all(finished(j) for j in priority)
            campaign.write(STATE,dict(at=campaign.now(),pid=os.getpid(),phase='finished' if done else 'running',
                primary_job=primary,background_jobs={j:c.pid for j,c in children.items()},
                active_batch_ids=sorted(active),actor_slots_by_endpoint=slots,cap_per_endpoint=8,
                active_reservation_slots=sum(slots.values()),
                reservation_kinds={k:sum(e['slots'] for e in registry['reservations'] if e['kind']==k)
                    for k in {e['kind'] for e in registry['reservations']}},
                tuning_scores=scores,base_paused=True,parallel_batch_limit=window))
            if 'full_terminal_round350' in plan:
                from scripts.full_terminal_comparison_round350 import report
                report(R)
            if done and not children:break
            time.sleep(10)


if __name__=='__main__':
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
        os.environ.pop(key,None)
    parser=argparse.ArgumentParser();parser.add_argument('--job');args=parser.parse_args()
    worker(args.job) if args.job else coordinate()
