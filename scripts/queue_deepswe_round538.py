"""Gate the full registered matrix on real infrastructure and model pilots."""
import concurrent.futures, copy, fcntl, json, os, socket, subprocess, sys, threading, time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/full_six_nodes_round538_20261106';sys.path.insert(0,str(R))
P=R/'.venvs/new_benchmarks_round537/bin/python';G=R/'.venvs/paper_baselines_round401/bin/python'
LOCK=threading.Lock();LIVE={};JOBS=[]

def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,value):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp-'+str(threading.get_ident()));t.write_text(json.dumps(value,indent=2));t.replace(p)
def scores(job):
    selected={}
    for p in sorted(Path(job['folder']).glob('tasks/*/outcome_*.json')):
        row=read(p)
        if row.get('valid'):selected.setdefault(row['task'],row)
    return selected
def status(phase):
    rows=[]
    for job in JOBS:
        values=scores(job);rows.append(dict(arm=job['arm'],completed=len(values),planned=len(job['tasks']),
            mean=sum(x['score'] for x in values.values())/len(values) if values else None))
    with LOCK:live=dict(LIVE)
    write(D/'deepswe_queue.json',dict(at=time.time(),phase=phase,jobs=rows,workers=live))

from power_agent.full_campaign_round538 import reserved,adopt,drained
def main():
    for key in list(os.environ):
        if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
    os.environ.update(AGENTBAY_LOG_LEVEL='CRITICAL',LITELLM_LOCAL_MODEL_COST_MAP='True',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='2')
    with (D/'deepswe_queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=read(D/'protocol.json');JOBS.extend(protocol['deepswe_jobs'])
        status('full_dispatch_starting')
        from loguru import logger
        logger.remove()
        from power_agent.agentbay_key_pool_round395 import install,PRIVATE
        from power_agent.agentbay_launch_round377 import launch_slot
        install()
        from agentbay import AgentBay,CreateSessionParams
        from agentbay._common.params.lifecycle_policy import LifecyclePolicy
        key=json.loads(PRIVATE.read_text())['keys'][0]
        gateways=[];sessions={};session_lock=threading.Lock();session_started={}
        env=dict(os.environ,PYTHONPATH=str(R))
        try:
            from scripts.run_research_supplement_round326 import environment
            for job in JOBS:
                f=Path(job['folder']);f.mkdir(parents=True,exist_ok=True)
                with socket.socket() as sock:sock.bind(('0.0.0.0',0));job['port']=sock.getsockname()[1]
                write(f/'job.json',job)
                gateway_env=environment(f);gateway_env.update(env,RESEARCH_GATEWAY_PORT=str(job['port']),
                    SKILLSBENCH_CONCURRENCY_PER_ARM='48',SKILLSBENCH_CONCURRENCY_PER_BACKEND='12')
                log=(f/'gateway.log').open('ab')
                process=subprocess.Popen([str(G),str(R/'scripts/experiment_gateway_round509.py')],cwd=R,env=gateway_env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
                log.close();gateways.append(process)
                import httpx
                for _ in range(180):
                    if process.poll() is not None:raise RuntimeError('New-benchmark gateway exited: '+job['arm'])
                    try:
                        if httpx.get(f"http://127.0.0.1:{job['port']}/health",timeout=2,trust_env=False).status_code==200:break
                    except httpx.HTTPError:pass
                    time.sleep(1)
                else:raise RuntimeError('Gateway readiness timed out')
            def worker_session(client,worker):
                with session_lock:sid=sessions.get(worker)
                if sid and time.time()-session_started.get(worker,0)>=660*60:
                    old=client.get(sid).session
                    if old:client.delete(old)
                    with session_lock:
                        sessions.pop(worker,None);session_started.pop(worker,None)
                        write(D/'deepswe_worker_sessions.json',sessions)
                    sid=None
                if sid and client.get(sid).session is None:
                    with session_lock:
                        sessions.pop(worker,None);write(D/'deepswe_worker_sessions.json',sessions)
                    sid=None
                if not sid:
                    with launch_slot():
                        allocation=client.create(CreateSessionParams(image_id='imgc-0ab5tdsjesr71dh6e',policy_id='mpg-04poml0tun4ybnp3k',
                            lifecycle_policy=LifecyclePolicy(idle_release_timeout=60,max_runtime=1000)))
                    if allocation.session is None:raise RuntimeError('DeepSWE VM allocation failed')
                    sid=allocation.session.session_id
                    with session_lock:
                        sessions[worker]=sid;session_started[worker]=time.time()
                        write(D/'deepswe_worker_sessions.json',sessions)
                return sid
            def worker(item):
                job,task=item;worker=threading.current_thread().name
                with LOCK:LIVE[worker]=dict(arm=job['arm'],task=task,phase='waiting_for_model')
                from power_agent.new_benchmark_runtime_round550 import wait_for_model
                wait_for_model(job)
                with LOCK:LIVE[worker]=dict(arm=job['arm'],task=task,phase='allocating')
                client=AgentBay(api_key=key);sid=worker_session(client,worker)
                f=Path(job['folder'])/'tasks'/task;f.mkdir(parents=True,exist_ok=True)
                previous=[int(p.stem.rsplit('_',1)[-1]) for p in f.glob('outcome_*.json')]
                first=max(previous,default=0)+1
                for attempt in range(first,first+2):
                    if task in scores(job):return True
                    if attempt!=first:sid=worker_session(client,worker)
                    old=f/f'outcome_{attempt}.json'
                    if old.exists():continue
                    with LOCK:LIVE[worker]=dict(arm=job['arm'],task=task,phase='running',session_id=sid)
                    with (f/f'attempt_{attempt}.log').open('ab') as log:
                        child=subprocess.Popen([str(P),str(R/'scripts/run_deepswe_trial_round537.py'),'--job',str(Path(job['folder'])/'job.json'),
                            '--task',task,'--session',sid,'--attempt',str(attempt)],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
                        code=child.wait()
                    if not old.exists():write(old,dict(valid=False,task=task,process_exit=code))
                    if read(old).get('valid'):
                        with LOCK:LIVE.pop(worker,None)
                        return True
                with LOCK:LIVE.pop(worker,None)
                return False
            for j in JOBS:adopt(j,'deepswe')
            pending=[(j,t) for t in JOBS[0]['tasks'] for j in JOBS if t not in scores(j) and not reserved('deepswe',j['arm'],t)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.environ.get('NEW_BENCH_DEEPSWE_WORKERS','38')),thread_name_prefix='worker') as pool:
                futures=[pool.submit(worker,item) for item in pending]
                while not all(f.done() for f in futures):status('full_matrix_running');time.sleep(30)
                for future in futures:future.result()
            while not drained('deepswe'):
                status('waiting_for_existing_pilots');time.sleep(15)
            for j in JOBS:adopt(j,'deepswe')
            tail=[(j,t) for j in JOBS for t in j['tasks'] if t not in scores(j) and reserved('deepswe',j['arm'],t)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=4,thread_name_prefix='worker') as pool:
                futures=[pool.submit(worker,item) for item in tail]
                while not all(f.done() for f in futures):status('finishing_retained_pilot_tasks');time.sleep(30)
                for future in futures:future.result()
            status('complete' if all(len(scores(j))==len(j['tasks']) for j in JOBS) else 'remaining_infrastructure_failures')
        finally:
            for process in gateways:
                process.terminate()
            for process in gateways:
                try:process.wait(timeout=20)
                except subprocess.TimeoutExpired:process.kill();process.wait()
            for sid in sessions.values():
                try:
                    client=AgentBay(api_key=key);session=client.get(sid).session
                    if session:client.delete(session)
                except Exception:pass

if __name__=='__main__':main()
