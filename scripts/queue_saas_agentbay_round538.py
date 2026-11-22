"""Original SaaS-Bench on reusable isolated VMs, then the full arm matrix."""
import concurrent.futures,fcntl,json,os,shlex,socket,subprocess,sys,tarfile,threading,time,uuid
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/full_six_nodes_round538_20261106';sys.path.insert(0,str(R))
P=R/'artifacts/clawarena_team_env_round305/bin/python';G=R/'.venvs/paper_baselines_round401/bin/python'
LOCK=threading.Lock();LIVE={};SESSIONS={};CHILDREN=[];RELAY_WORKERS={};JOBS=[];SESSION_STARTED={}
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp-'+str(threading.get_ident()));t.write_text(json.dumps(v,indent=2));t.replace(p)
def port():
    with socket.socket() as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]
def values(j):
    selected={}
    for p in sorted(Path(j['folder']).glob('tasks/*/outcome_*.json')):
        r=read(p)
        if r.get('valid'):selected.setdefault(r['task'],r)
    return selected
def status(phase,**extra):
    rows=[]
    for j in JOBS:
        v=values(j);rows.append(dict(arm=j['arm'],completed=len(v),planned=len(j['tasks']),mean=sum(r['score'] for r in v.values())/len(v) if v else None))
    with LOCK:live=dict(LIVE)
    write(D/'saas_queue.json',dict(at=time.time(),phase=phase,jobs=rows,workers=live,**extra))
def command(s,text,timeout=60):
    r=s.command.run(text,timeout_ms=timeout*1000)
    if not r.success or getattr(r,'exit_code',0):raise RuntimeError('AgentBay SaaS command failed')
    return r.output
def upload(s,path,remote):
    for attempt in range(3):
        r=s.file_system.upload_file(local_path=str(path),remote_path=remote,wait_timeout=1800)
        if r.success:return
        time.sleep(5*(attempt+1))
    raise RuntimeError('AgentBay SaaS upload failed: '+path.name)
def download(s,remote,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    r=s.file_system.download_file(remote_path=remote,local_path=str(path))
    if not r.success:raise RuntimeError('AgentBay SaaS download failed')

from power_agent.full_campaign_round538 import reserved,adopt,drained
def main():
    for key in list(os.environ):
        if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
    os.environ.update(AGENTBAY_LOG_LEVEL='CRITICAL',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        NUMEXPR_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='2')
    with (D/'saas_queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=read(D/'protocol.json');JOBS.extend(protocol['saas_jobs']);SESSIONS.update(read(D/'saas_worker_sessions.json'));SESSION_STARTED.update(read(D/'saas_worker_started.json'))
        status('full_dispatch_starting')
        from loguru import logger
        logger.remove()
        from power_agent.agentbay_key_pool_round395 import install,PRIVATE
        from power_agent.agentbay_launch_round377 import launch_slot
        install()
        from agentbay import AgentBay,CreateSessionParams
        from agentbay._common.params.lifecycle_policy import LifecyclePolicy
        from scripts.run_research_supplement_round326 import environment
        import httpx
        key=json.loads(PRIVATE.read_text())['keys'][0];env=dict(os.environ,PYTHONPATH=str(R))
        tasks={p.parent.name:read(p) for p in (R/'third_party/SaaS-Bench/tasks').glob('*/*/*/meta.json')}
        router_conf={'port':port()}
        try:
            for j in JOBS:
                f=Path(j['folder']);f.mkdir(parents=True,exist_ok=True);j['port']=port();write(f/'job.json',j)
                e=environment(f);e.update(env,RESEARCH_GATEWAY_PORT=str(j['port']),SKILLSBENCH_CONCURRENCY_PER_ARM='24',SKILLSBENCH_CONCURRENCY_PER_BACKEND='12')
                with (f/'gateway.log').open('ab') as log:
                    child=subprocess.Popen([str(G),str(R/'scripts/experiment_gateway_round509.py')],cwd=R,env=e,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
                CHILDREN.append(child)
                for _ in range(180):
                    if child.poll() is not None:raise RuntimeError('SaaS sampling gateway exited')
                    try:
                        if httpx.get(f"http://127.0.0.1:{j['port']}/health",trust_env=False,timeout=2).status_code==200:break
                    except httpx.HTTPError:pass
                    time.sleep(1)
                else:raise RuntimeError('SaaS sampling gateway did not become ready')
                router_conf[j['arm']]=f"http://127.0.0.1:{j['port']}"
            write(D/'saas_router.json',router_conf)
            with (D/'saas_router.log').open('ab') as log:
                CHILDREN.append(subprocess.Popen([str(G),str(R/'scripts/saas_sampling_router_round538.py')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log))
            for _ in range(60):
                try:
                    if httpx.get(f"http://127.0.0.1:{router_conf['port']}/health",trust_env=False,timeout=2).status_code==200:break
                except httpx.HTTPError:pass
                time.sleep(1)
            else:raise RuntimeError('SaaS router did not become ready')
            def attach_relay(session,worker):
                command(session,'mkdir -p /tmp/skillsbench-official')
                upload(session,R/'scripts/skillsbench_vm_relay_round310.py','/tmp/skillsbench-official/relay.py')
                stop="import pathlib,json,os,signal; p=pathlib.Path('/tmp/newbench537/relay_supervisor.json'); d=json.loads(p.read_text()) if p.exists() else {}; pid=d.get('supervisor_pid'); c=pathlib.Path('/proc')/str(pid)/'cmdline'; os.kill(pid,signal.SIGTERM) if pid and c.exists() and b'/tmp/newbench537/relay_supervisor.json' in c.read_bytes() else None"
                command(session,'python3 -c '+shlex.quote(stop));time.sleep(2)
                secret=uuid.uuid4().hex
                session.file_system.write_file('/tmp/skillsbench-official/relay.key',secret+'\n')
                command(session,'nohup /tmp/newbench537/python313/bin/python3.13 /tmp/newbench537/supervisor.py --state /tmp/newbench537/relay_supervisor.json -- python3 /tmp/skillsbench-official/relay.py >/tmp/newbench537/relay.log 2>&1 </dev/null &')
                link=session.get_link(protocol_type='https',port=18811)
                if not link.success:raise RuntimeError('SaaS model relay unavailable')
                config=D/'private'/f'saas-{worker}.json';write(config,dict(session_id=session.session_id,url=link.data,key=secret,model_gateway=f"http://127.0.0.1:{router_conf['port']}"));config.chmod(0o600)
                workers=[]
                for _ in range(2):
                    with (D/'saas_relay.log').open('ab') as log:
                        child=subprocess.Popen([str(P),str(R/'scripts/skillsbench_relay_worker_round310.py'),'--config',str(config)],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
                    CHILDREN.append(child);workers.append(child)
                RELAY_WORKERS[worker]=workers
            cache=D/'saas-env.tar.gz'
            def worker(item):
                j,task=item;name=threading.current_thread().name
                try:
                    with LOCK:LIVE[name]=dict(arm=j['arm'],task=task,phase='waiting_for_model')
                    from power_agent.new_benchmark_runtime_round550 import wait_for_model
                    wait_for_model(j)
                    with LOCK:LIVE[name]=dict(arm=j['arm'],task=task,phase='preparing')
                    client=AgentBay(api_key=key)
                    with LOCK:sid=SESSIONS.get(name)
                    session=client.get(sid).session if sid else None
                    if sid and session is not None and time.time()-SESSION_STARTED.get(name,0)>=660*60:
                        client.delete(session);session=None
                    if sid and session is None:
                        for child in RELAY_WORKERS.pop(name,[]):
                            child.terminate()
                            try:child.wait(timeout=10)
                            except subprocess.TimeoutExpired:child.kill();child.wait()
                        with LOCK:
                            SESSIONS.pop(name,None);write(D/'saas_worker_sessions.json',SESSIONS)
                        sid=None
                    fresh=not sid
                    if fresh:
                        for allocation_attempt in range(6):
                            with launch_slot():
                                allocation=client.create(CreateSessionParams(image_id='imgc-0ab5tdsjesr71dh6e',policy_id='mpg-04poml0tun4ybnp3k',lifecycle_policy=LifecyclePolicy(idle_release_timeout=60,max_runtime=1000)))
                            if allocation.session is not None:break
                            time.sleep(15)
                        if allocation.session is None:raise RuntimeError('SaaS VM allocation failed')
                        session=allocation.session;sid=session.session_id
                        with LOCK:
                            SESSIONS[name]=sid;SESSION_STARTED[name]=time.time()
                            write(D/'saas_worker_sessions.json',SESSIONS);write(D/'saas_worker_started.json',SESSION_STARTED)
                    if name not in RELAY_WORKERS:
                        command(session,'mkdir -p /tmp/newbench537')
                        prepared=command(session,'test -f /tmp/newbench537/full538_runtime.ready && echo ready || true').strip()=='ready'
                        if not prepared:
                            for source,target in [(D/'python313.tar.gz','python313.tar.gz'),(D/'saas-source.tar.gz','source.tar.gz'),(cache,'saas-env.tar.gz'),(R/'scripts/process_supervisor_round457.py','supervisor.py'),(R/'scripts/saas_agentbay_agent_round537.py','saas_agentbay_agent537.py')]:upload(session,source,'/tmp/newbench537/'+target)
                            command(session,'cd /tmp/newbench537 && tar -xzf python313.tar.gz && tar -xzf source.tar.gz && tar -xzf saas-env.tar.gz && touch full538_runtime.ready',300)
                        attach_relay(session,name)
                    sites=tasks[task]['meta_data']['sites']
                    archive_names={'code-server':'mw-code-server.tar','onlyoffice':'mw-onlyoffice.tar','owncloud':'mw-owncloud.tar','e-label':'mw-elabel.tar'}
                    # Each VM is dedicated to one worker. Release unused image
                    # caches before the next large app, never active containers.
                    command(session,'if [ -z "$(sudo docker ps -q)" ] && [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -lt 24 ]; then sudo docker image prune -af >/tmp/newbench537/prune.log && rm -f /tmp/newbench537/loaded_apps.txt; fi',180)
                    ready=set(command(session,'cat /tmp/newbench537/loaded_apps.txt 2>/dev/null || true').splitlines())
                    for site in sites:
                        if site in ready:continue
                        archive=R/'third_party/SaaS-Bench/docker/images'/archive_names.get(site,'mw-'+site+'.tar')
                        while not archive.exists():time.sleep(15)
                        remote='/tmp/newbench537/'+archive.name
                        upload(session,archive,remote)
                        command(session,'sudo docker load -i '+shlex.quote(remote)+' >/tmp/newbench537/load.log && rm -f '+shlex.quote(remote),900)
                        command(session,'echo '+shlex.quote(site)+' >> /tmp/newbench537/loaded_apps.txt')
                    f=Path(j['folder'])/'tasks'/task;f.mkdir(parents=True,exist_ok=True)
                    attempts=[int(p.stem.rsplit('_',1)[-1]) for p in f.glob('outcome_*.json')
                              if p.stem.rsplit('_',1)[-1].isdigit()]
                    first=max(attempts,default=0)+1
                    for attempt in range(first,first+2):
                        if task in values(j):return True
                        if (f/f'outcome_{attempt}.json').exists():continue
                        token=j['arm']+'-'+task+'-'+str(attempt);remote='/tmp/newbench537/runs/'+token
                        settings=dict(LLM_MODEL=j['served_model'],LLM_API_KEY='local-experiment',
                            LLM_BASE_URL=f"http://127.0.0.1:18811/{j['arm']}/{j['gateway_arm']}/{task}/v1",
                            JUDGE_MODEL=j['served_model'],JUDGE_API_KEY='local-experiment',JUDGE_BASE_URL='http://127.0.0.1:18811/fixed-judge/v1',
                            PYTHONPATH='/tmp/newbench537:/tmp/newbench537/SaaS-Bench',PATH='/tmp/newbench537/env/bin:/usr/local/bin:/usr/bin:/bin',
                            SAAS_SLOT_PREFIX='newbench537_'+j['arm'],SAAS_ROLLOUT_ID=token,SAAS_LLM_TIMEOUT='1200',ANONYMIZED_TELEMETRY='false')
                        args=['env']+[k+'='+v for k,v in settings.items()]+['/tmp/newbench537/env/bin/python','-m','saas_bench.run','--tasks-dir','tasks','--task-ids',task,'--workers','1','--max-steps','400','--hostname','127.0.0.1','--agent-module','saas_agentbay_agent537','--result-dir',remote]
                        shell='unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY; cd /tmp/newbench537/SaaS-Bench; '+shlex.join(args)+'; echo $? > '+shlex.quote(remote+'.rc')
                        command(session,'mkdir -p /tmp/newbench537/runs')
                        script=remote+'.sh'
                        if not session.file_system.write_file(script,shell).success:raise RuntimeError('SaaS task script staging failed')
                        command(session,'mkdir -p /tmp/newbench537/runs && nohup /tmp/newbench537/python313/bin/python3.13 /tmp/newbench537/supervisor.py --state '+shlex.quote(remote+'.supervisor.json')+' -- bash '+shlex.quote(script)+' >'+shlex.quote(remote+'.log')+' 2>&1 </dev/null &')
                        while True:
                            result=json.loads(command(session,"python3 -c "+shlex.quote("import pathlib,json; p=pathlib.Path("+repr(remote+'.rc')+"); print(json.dumps({'done':p.exists()}))")))
                            with LOCK:LIVE[name]=dict(arm=j['arm'],task=task,phase='running',session_id=sid)
                            if result['done']:break
                            time.sleep(20)
                        code="import pathlib,json; p=pathlib.Path("+repr(remote)+")/"+repr(j['served_model'].replace('/','_').replace(':','_'))+"; print(json.dumps({'agent':json.loads((p/"+repr(task+'_r0.json')+").read_text()) if (p/"+repr(task+'_r0.json')+").exists() else {}, 'verify':json.loads((p/"+repr(task+'_r0_verify.json')+").read_text()) if (p/"+repr(task+'_r0_verify.json')+").exists() else {}}))"
                        data=json.loads(command(session,'python3 -c '+shlex.quote(code),60));write(f/f'raw_{attempt}.json',data)
                        verifier=data['verify'];agent=data['agent'];valid=verifier.get('status') in ('PASS','FAIL') and bool(agent.get('trajectory'))
                        write(f/f'outcome_{attempt}.json',dict(at=time.time(),task=task,arm=j['arm'],valid=valid,score=verifier.get('score'),verify_status=verifier.get('status'),agent_status=agent.get('status'),trajectory_steps=len(agent.get('trajectory',[]))))
                        logpath=f/f'attempt_{attempt}.log'
                        download(session,remote+'.log',logpath)
                        if valid:return True
                    return False
                except Exception as exc:
                    with LOCK:LIVE[name]=dict(arm=j['arm'],task=task,phase='infrastructure_error',error=type(exc).__name__)
                    f=Path(j['folder'])/'tasks'/task;write(f/'infrastructure_error.json',dict(at=time.time(),type=type(exc).__name__,message=str(exc)[:300]))
                    return False
                finally:
                    with LOCK:
                        if LIVE.get(name,{}).get('phase')!='infrastructure_error':LIVE.pop(name,None)
            for j in JOBS:adopt(j,'saas')
            pending=[(j,t) for t in JOBS[0]['tasks'] for j in JOBS if t not in values(j) and not reserved('saas',j['arm'],t)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.environ.get('NEW_BENCH_SAAS_WORKERS','20')),thread_name_prefix='worker') as pool:
                futures=[pool.submit(worker,item) for item in pending]
                while not all(f.done() for f in futures):status('full_matrix_running');time.sleep(30)
                for f in futures:f.result()
            while not drained('saas'):
                status('waiting_for_existing_pilots');time.sleep(15)
            for j in JOBS:adopt(j,'saas')
            tail=[(j,t) for j in JOBS for t in j['tasks'] if t not in values(j)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=2,thread_name_prefix='worker') as pool:
                futures=[pool.submit(worker,item) for item in tail]
                while not all(f.done() for f in futures):status('finishing_retained_pilot_tasks');time.sleep(30)
                for future in futures:future.result()
            status('complete' if all(len(values(j))==len(j['tasks']) for j in JOBS) else 'remaining_infrastructure_failures')
        finally:
            for child in CHILDREN:child.terminate()
            for child in CHILDREN:
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:child.kill();child.wait()
            for sid in SESSIONS.values() if read(D/'saas_queue.json').get('phase')=='complete' else []:
                try:
                    client=AgentBay(api_key=key);session=client.get(sid).session
                    if session:client.delete(session)
                except Exception:pass

if __name__=='__main__':main()
