"""Fill remote inference slots with already registered candidate ablations.

Several environment workers prepare concurrently; all model calls still use
one physical cap12 per host. Existing score folders/locks remain authoritative.
"""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import queue_post_exploration_round417 as followup
from scripts.queue_skills_tuning_round416 import read,write,environment,model_state
from scripts.shared_endpoint_actor_reservations import process_live
RUN=ROOT/'artifacts/remote_refill_round420_20261030'


def run(role):
    directory=RUN/role;directory.mkdir(parents=True,exist_ok=True)
    with (directory/'queue.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        jobs=followup.prepare()['roles'][role]['new_skills']
        previous=read(directory/'status.json')
        active={k:v for k,v in previous.get('active',{}).items() if process_live(v)}
        last={}
        while True:
            for name,pid in list(active.items()):
                if not process_live(pid):active.pop(name);last[name]=time.time()
            rows=[]
            for job in jobs:
                valid=followup.new_result(job)
                rows.append(dict(id=job['id'],valid=valid,planned=81,pid=active.get(job['id'])))
                if valid==81 or job['id'] in active or time.time()-last.get(job['id'],0)<90:continue
                folder=Path(job['campaign'])/'jobs'/f'skillsbench_{job["policy"]}_s333'
                folder.mkdir(parents=True,exist_ok=True)
                with (folder/'coordinator.lock').open('a') as tasklock:
                    try:fcntl.flock(tasklock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                env=environment();env.update(GOMAXPROCS='2',TOKIO_WORKER_THREADS='1',SKILLSBENCH_VM_PREPARATIONS='4')
                with (directory/(job['id']+'.log')).open('a') as log:
                    child=subprocess.Popen(followup.command(role,job,True),cwd=ROOT,env=env,
                        stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
                active[job['id']]=child.pid
            finished=all(r['valid']==81 for r in rows)
            state=dict(at=time.time(),pid=os.getpid(),phase='finished' if finished else 'running',
                role=role,active=active,jobs=rows,physical_cap=12,environment_workers_per_job=12,
                admission='Explicit user request to fill remote slots; preregistered ablations overlap exploration.')
            write(directory/'status.json',state)
            if finished:return
            time.sleep(20)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--role',choices=['147','168'],required=True)
    run(parser.parse_args().role)
