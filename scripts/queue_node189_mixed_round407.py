"""Node189: wait for old experiments, then mix three resumable benchmark groups."""
import argparse,fcntl,json,os,signal,socket,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import queue_main_ablation_round404 as shared

def run(endpoint):
    plan=shared.prepare();directory=shared.RUN/'node189';jobs=[j for j in plan['jobs'] if j['role']=='node189']
    with (directory/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=shared.read(directory/'state.json');started=state.get('started');approved=set(state.get('approved_groups',[]))
        active={};last={};env=shared.environment('node189')
        # Existing detached batch runners are adopted after a master restart.
        for proc in Path('/proc').glob('[0-9]*/cmdline'):
            try:argv=proc.read_bytes().split(b'\0')
            except OSError:continue
            if not any(a.endswith(b'/run_main_ablation_round404.py') for a in argv):continue
            if str(directory/'campaign').encode() not in argv:continue
            for job in jobs:
                if job['policy'].encode() in argv and str(job['seed']).encode() in argv and shared.process_live(int(proc.parent.name)):
                    active[job['id']]=int(proc.parent.name)
        while True:
            health=shared.model_state(endpoint)
            if started is None:
                previous=[p for p in shared.existing_experiments() if p['pid'] not in [os.getpid(),os.getppid()]
                    and 'queue_node189_mixed_round407.py' not in p['scripts']]
                if previous or not health['ready']:
                    shared.write(directory/'status.json',dict(at=time.time(),host=socket.gethostname(),pid=os.getpid(),
                        phase='waiting_for_existing_experiments',predecessors=previous,model=health,budget_clock_started=False))
                    time.sleep(20);continue
                started=time.time();print('Old experiments drained; starting mixed ablation queue.',flush=True)
            for name,pid in list(active.items()):
                if not shared.process_live(pid):del active[name];last[name]=time.time()
            core=[j for j in jobs if j['priority']=='ablation']
            pending=[j for j in core if not shared.complete(j)]
            global_core=[j for j in plan['jobs'] if j['priority']=='ablation']
            global_done=all(shared.complete(j) for j in global_core)
            eligible=pending
            if not pending and global_done:
                elapsed=(time.time()-started)/3600
                for group in dict.fromkeys(j['reserve_group'] for j in jobs if j['priority']=='multiseed'):
                    cohort=[j for j in jobs if j['reserve_group']==group and not shared.complete(j)]
                    if cohort and (group in approved or sum(j['estimated_hours'] for j in cohort)<=40-elapsed):
                        approved.add(group);eligible=cohort;break
            if health['ready']:
                for job in eligible:
                    if len(active)>=3:break
                    if job['id'] in active or shared.job_busy(job) or time.time()-last.get(job['id'],0)<60:continue
                    logpath=directory/'logs'/(job['id']+'.log');logpath.parent.mkdir(exist_ok=True,parents=True)
                    with logpath.open('a') as log:
                        child=subprocess.Popen(shared.command(job,endpoint),cwd=ROOT,env=env,stdout=log,stderr=log,
                            stdin=subprocess.DEVNULL,start_new_session=True)
                    active[job['id']]=child.pid;print('START',job['id'],child.pid,flush=True)
            phase='running' if active else ('waiting_for_other_node_ablations' if not global_done else 'finished')
            if pending and not active:phase='waiting_for_model' if not health['ready'] else 'waiting_for_batch_owner'
            state=dict(at=time.time(),host=socket.gethostname(),pid=os.getpid(),started=started,
                active_jobs=[dict(id=k,pid=v) for k,v in active.items()],approved_groups=sorted(approved))
            shared.write(directory/'state.json',state)
            shared.write(directory/'status.json',dict(state,phase=phase,model=health,concurrency=12,parallel_batches=3,
                own_ablations_finished=sum(shared.complete(j) for j in core),own_ablations_planned=len(core),
                all_ablations_finished=sum(shared.complete(j) for j in global_core),all_ablations_planned=len(global_core),
                elapsed_hours=(time.time()-started)/3600,pending_ablations=[j['id'] for j in pending]))
            if global_done:shared.write(shared.RUN/'all_ablations_complete.json',dict(at=time.time(),completed=15))
            if phase=='finished':return
            time.sleep(20)

def supervise(endpoint):
    directory=shared.RUN/'node189';directory.mkdir(parents=True,exist_ok=True)
    with (directory/'supervisor.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:print('Node189 supervisor already running.',flush=True);return
        stopping=False;child=None
        def stop(*_):
            nonlocal stopping
            stopping=True
            if child and child.poll() is None:child.terminate()
        signal.signal(signal.SIGTERM,stop)
        while not stopping:
            with (directory/'queue.log').open('a') as log:
                child=subprocess.Popen([sys.executable,'-u',__file__,'--endpoint',endpoint],cwd=ROOT,
                    stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
            shared.write(directory/'supervisor.json',dict(pid=os.getpid(),host=socket.gethostname(),child_pid=child.pid,at=time.time()))
            code=child.wait();status=shared.read(directory/'status.json')
            if code==0 and status.get('phase')=='finished':return
            if not stopping:time.sleep(10)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--endpoint',default='http://127.0.0.1:18600');parser.add_argument('--supervise',action='store_true');args=parser.parse_args()
    (supervise if args.supervise else run)(args.endpoint)
