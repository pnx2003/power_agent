"""Official BenchFlow/Claude Code paired sweep; four real Docker VMs per arm."""
import concurrent.futures
from datetime import datetime,timezone
import json,os,shlex,subprocess,tarfile,threading,time,uuid
from pathlib import Path
from dotenv import load_dotenv
from loguru import logger
from agentbay import AgentBay,CreateSessionParams
from agentbay._common.params.lifecycle_policy import LifecyclePolicy
logger.remove()
ROOT=Path('/cpfs01/pnx/power_agent');D=Path(os.environ.get('SKILLSBENCH_RUN_DIR',str(ROOT/'artifacts/skillsbench_official_round310_20261019')))
CONCURRENCY_PER_ARM=int(os.environ.get('SKILLSBENCH_CONCURRENCY_PER_ARM','4'))
INTERNAL_NO_PROXY='127.0.0.1,localhost,::1,'+','.join(f'172.{i}.0.1' for i in range(16,32))
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python';RELAY_PYTHON=str(ROOT/'artifacts/clawarena_team_env_round305/bin/python')
load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(key,None)
LOCK=threading.Lock();manifest=json.loads((D/'manifest.json').read_text());workers={};relay_children=[]

def now():return datetime.now(timezone.utc).isoformat()
def save(name,value):
    path=D/name;path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)
def update():
    counts={arm:{} for arm in ('base','thought05')};scores={}
    for arm in counts:
        selected=[r for r in manifest['rows'] if r['arm']==arm]
        for row in selected:counts[arm][row['phase']]=counts[arm].get(row['phase'],0)+1
        valid=[r for r in selected if r.get('valid')]
        tested=[r for r in valid if r.get('test_pass_fraction') is not None]
        mean=sum(r['reward'] for r in valid)/len(valid) if valid else None
        scores[arm]=dict(valid=len(valid),full_passes=sum(r['reward']==1 for r in valid),partial_passes=sum(0<r['reward']<1 for r in valid),mean_score=mean,official_mean_reward=mean,
            tasks_with_test_reports=len(tested),mean_test_pass_fraction=sum(r['test_pass_fraction'] for r in tested)/len(tested) if tested else None)
    base={r['task']:r for r in manifest['rows'] if r['arm']=='base' and r.get('valid')}
    pairs=[(r,base[r['task']]) for r in manifest['rows'] if r['arm']=='thought05' and r.get('valid') and r['task'] in base]
    calls=[]
    journal=D/'physical_calls.jsonl'
    if journal.exists():
        for line in journal.read_text().splitlines():
            try:calls.append(json.loads(line))
            except json.JSONDecodeError:continue
    def usage(rows):return dict(requests=len(rows),input_tokens=sum((r.get('usage') or {}).get('prompt_tokens',0) for r in rows),output_tokens=sum((r.get('usage') or {}).get('completion_tokens',0) for r in rows),failed_requests=sum(r.get('status')!=200 for r in rows))
    names={r['task'] for r in manifest['rows']};common={a['task'] for a,b in pairs}
    costs={arm:dict(all_attempts=usage([r for r in calls if r['arm']==arm and r.get('scenario') in names]),paired=usage([r for r in calls if r['arm']==arm and r.get('scenario') in common])) for arm in ('base','thought05')}
    save('manifest.json',manifest)
    test_pairs=[(a,b) for a,b in pairs if a.get('test_pass_fraction') is not None and b.get('test_pass_fraction') is not None]
    save('progress.json',dict(at=now(),controller_pid=os.getpid(),harness='Official BenchFlow0.6.3 / claude-agent-acp',planned=len(manifest['rows']),counts=counts,scores=scores,workers=workers,
        paired=dict(tasks=len(pairs),base_full_passes=sum(b['reward']==1 for a,b in pairs),method_full_passes=sum(a['reward']==1 for a,b in pairs),base_mean_score=sum(b['reward'] for a,b in pairs)/len(pairs) if pairs else None,method_mean_score=sum(a['reward'] for a,b in pairs)/len(pairs) if pairs else None,
            tasks_with_test_reports=len(test_pairs),base_test_pass_fraction=sum(b['test_pass_fraction'] for a,b in test_pairs)/len(test_pairs) if test_pairs else None,method_test_pass_fraction=sum(a['test_pass_fraction'] for a,b in test_pairs)/len(test_pairs) if test_pairs else None),
        physical_costs=costs,unknown_not_zero=True,concurrency_per_arm=CONCURRENCY_PER_ARM,resource_policy='Original per-task CPU/memory/timeouts; tasks needing larger machines remain blocked.'))

def command(session,text,timeout=30,attempts=1):
    for attempt in range(attempts):
        try:
            r=session.command.run(text,timeout_ms=timeout*1000)
            if not r.success or r.exit_code!=0:raise RuntimeError((r.stderr or r.stdout or 'VM command failed')[-2000:])
            return r.stdout or ''
        except Exception:
            if attempt+1==attempts:raise
            time.sleep(2*(attempt+1))

def upload(session,local,remote,asset_url=None):
    local=Path(local)
    # Small task archives also include generated calibration fixtures, which
    # are not in the shared public asset cache. Avoid context-sync uploads for
    # these and send their exact bytes through the working filesystem API.
    if local.stat().st_size<=1024*1024:
        import base64
        encoded=remote+'.base64-round405'
        response=session.file_system.write_file(encoded,base64.b64encode(local.read_bytes()).decode('ascii'))
        if not response.success:
            # The filesystem service fails on otherwise live workers. Use the
            # command API to transfer the same bytes; keep task data unchanged.
            command(session,'truncate -s 0 '+shlex.quote(encoded),timeout=30)
            data=base64.b64encode(local.read_bytes()).decode('ascii')
            for offset in range(0,len(data),32768):
                command(session,'printf %s '+shlex.quote(data[offset:offset+32768])+' >> '+shlex.quote(encoded),timeout=30)
        script='import base64,pathlib; p=pathlib.Path('+repr(encoded)+'); pathlib.Path('+repr(remote)+').write_bytes(base64.b64decode(p.read_text())); p.unlink()'
        command(session,'python3 -c '+shlex.quote(script),timeout=30)
        return
    if os.environ.get('SKILLSBENCH_RUNTIME_ASSET_PROXY')=='1' and (asset_url or local.name in {
            'chisel','verifier-tools.tar.gz','runtime.tar.gz','tasks_repair_round320.tar.gz','official_agent_runtime_round320.tar.gz'}):
        size=local.stat().st_size
        existing=command(session,'if test -f '+shlex.quote(remote)+'; then stat -c %s '+shlex.quote(remote)+'; else echo 0; fi').strip()
        if existing==str(size):return
        if local.name!='chisel':
            # The same immutable runtime archives are available over the existing
            # reverse proxy, avoiding AgentBay's failed context-sync upload path.
            temporary=remote+'.runtime-part'
            url=asset_url or 'http://skillsbench-runtime.local/'+local.name
            # Bounded range requests keep each AgentBay command short and retain
            # completed chunks after a network/SDK timeout.
            offset=int(command(session,'if test -f '+shlex.quote(temporary)+'; then stat -c %s '
                +shlex.quote(temporary)+'; else echo 0; fi').strip())
            while offset<size:
                end=min(size,offset+8*1024*1024)-1
                chunk=temporary+'.chunk'
                transferred=command(session,'curl -fsS --connect-timeout 10 --max-time 45 '
                    '--range '+str(offset)+'-'+str(end)+' --proxy http://127.0.0.1:18831 '
                    +shlex.quote(url)+' -o '+shlex.quote(chunk)
                    +'; pnx_skill_transfer_rc=$?; pnx_skill_chunk_bytes=$(stat -c %s '+shlex.quote(chunk)+' 2>/dev/null || echo 0); '
                    +'if { test "$pnx_skill_transfer_rc" = 0 || test "$pnx_skill_transfer_rc" = 28 || test "$pnx_skill_transfer_rc" = 18; } '
                    +'&& test "$pnx_skill_chunk_bytes" -gt 0 && test "$pnx_skill_chunk_bytes" -le '+str(end-offset+1)+'; then '
                    +'cat '+shlex.quote(chunk)+' >> '+shlex.quote(temporary)+' && rm '+shlex.quote(chunk)
                    +'; else exit 1; fi; stat -c %s '+shlex.quote(temporary),timeout=60)
                offset=int(transferred.strip())
            command(session,'test "$(stat -c %s '+shlex.quote(temporary)+')" = '+str(size)
                +' && mv '+shlex.quote(temporary)+' '+shlex.quote(remote),timeout=30)
            return
    if local.name=='chisel':
        # Some AgentBay sessions reject context-sync binary uploads. The
        # filesystem API remains available before the proxy tunnel exists.
        import base64
        parts=[]
        with local.open('rb') as source:
            while block:=source.read(512*1024):
                path=remote+'.round407-part'+str(len(parts));parts.append(path)
                result=session.file_system.write_file(path,base64.b64encode(block).decode('ascii'))
                if not result.success:raise RuntimeError('Tunnel binary chunk transfer failed')
        script='import base64,pathlib; parts='+repr(parts)+'; out=pathlib.Path('+repr(remote)+'); out.write_bytes(b"".join(base64.b64decode(pathlib.Path(p).read_text()) for p in parts)); assert out.stat().st_size=='+str(local.stat().st_size)+'; [pathlib.Path(p).unlink() for p in parts]'
        command(session,'python3 -c '+shlex.quote(script),timeout=60)
        return
    for attempt in range(3):
        r=session.file_system.upload_file(local_path=str(local),remote_path=remote)
        if r.success:return
        if attempt<2:time.sleep(3*(attempt+1))
    raise RuntimeError('VM upload failed: '+str(r.error_message)[:300])

def create_vm(client,arm,index):
    from power_agent.agentbay_launch_round377 import launch_slot,record
    maximum=int(os.environ.get('SKILLSBENCH_VM_ALLOCATION_ATTEMPTS','12'))
    attempt=0;last_error='No response from VM allocation service'
    while maximum==0 or attempt<maximum:
        attempt+=1
        with LOCK:
            outstanding=any(r['phase']=='queued' or r['phase']=='running' and r.get('worker')==f'{arm}-{index}'
                            for r in manifest['rows'] if r['arm']==arm)
        if not outstanding:raise RuntimeError('No unassigned task remains for this VM worker')
        try:
            job_path=D/'job.json'
            job=json.loads(job_path.read_text()) if job_path.exists() else {}
            from power_agent.experiment_priority_round376 import defer
            if job and not defer(job['policy'],job.get('seed',111)):
                from power_agent.skills_vm_pool_round376 import claim
                reused=claim(D)
                if reused:
                    session=client.get(reused).session
                    if session:return session
            if os.environ.get('SKILLSBENCH_VM_REUSE_ONLY')=='1':
                time.sleep(5)
                continue
            with launch_slot(float(os.environ.get('SKILLSBENCH_VM_START_INTERVAL','3'))):
                from power_agent.skills_image_round430 import selection, register_session
                image_id,_=selection()
                r=client.create(CreateSessionParams(image_id=image_id,policy_id='mpg-04poml0tun4ybnp3k',
                    labels={'experiment':os.environ.get('SKILLSBENCH_RUN_TAG','skillsbench-official-round310'),'arm':arm,'worker':str(index)},
                    lifecycle_policy=LifecyclePolicy(idle_release_timeout=60,max_runtime=1000)))
            if r.session:
                register_session(r.session.session_id,image_id)
                record(D,f'{arm}-{index}',attempt,True,'VM created')
                return r.session
            last_error=getattr(r,'error_message',None) or 'VM creation returned no session'
        except Exception as e:
            last_error=str(e)
        record(D,f'{arm}-{index}',attempt,False,last_error)
        time.sleep(min(30,3*attempt))
    raise RuntimeError('VM creation retries exhausted: '+last_error)

def ensure_runtime_space(session):
    from power_agent.skills_vm_space_round575 import ensure_space
    return ensure_space(session,command,manifest.get('rows',[]))


def bootstrap(session,identifier,reuse=False,prepared_runtime=False,model_gateway=None):
    ensure_runtime_space(session)
    if not reuse and not prepared_runtime:
        upload(session,D/'runtime.tar.gz','/tmp/skillsbench-official-runtime.tar.gz')
        setup='''set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
mkdir -p /tmp/skillsbench-official
cd /tmp/skillsbench-official
tar -xzf /tmp/skillsbench-official-runtime.tar.gz
chmod +x uv
if ! sudo docker info >/dev/null 2>&1; then
sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io docker-compose-v2 ca-certificates
sudo systemctl start docker
fi
printf '%s' '{"registry-mirrors":["https://docker.1panel.live","https://docker.m.daocloud.io"]}' | sudo tee /etc/docker/daemon.json >/dev/null
sudo systemctl restart docker
./uv venv --python /tmp/skillsbench-official/python/bin/python3 /tmp/skillsbench-official/env
./uv pip install --python env/bin/python --index-url https://mirrors.huaweicloud.com/repository/pypi/simple/ benchflow==0.6.3
touch /tmp/skillsbench-official/ready
'''
        ready_runtime=ROOT/'artifacts/skills_image_audit_round524_20261105/runtime_ready.json'
        if ready_runtime.exists():
            cached=json.loads(ready_runtime.read_text())
            network_install=('./uv venv --python /tmp/skillsbench-official/python/bin/python3 /tmp/skillsbench-official/env\n'
                './uv pip install --python env/bin/python --index-url https://mirrors.huaweicloud.com/repository/pypi/simple/ benchflow==0.6.3')
            offline_install=('curl -fLsS --retry 3 --continue-at - --connect-timeout 10 --max-time 600 '
                '--proxy http://127.0.0.1:18831 '+shlex.quote(cached['asset_url'])
                +' -o /tmp/skillsbench-official/benchflow-env524.tar.gz\n'
                'tar -xzf /tmp/skillsbench-official/benchflow-env524.tar.gz -C /tmp/skillsbench-official\n'
                'env/bin/python -c '+shlex.quote('from importlib.metadata import version; import benchflow; assert version("benchflow")=="0.6.3"'))
            assert network_install in setup
            setup=setup.replace(network_install,offline_install)
        session.file_system.write_file('/tmp/skillsbench-official-setup.sh',setup)
        command(session,'nohup bash /tmp/skillsbench-official-setup.sh >/tmp/skillsbench-official-setup.log 2>&1 < /dev/null & echo $!')
        deadline=time.monotonic()+1500
        while time.monotonic()<deadline:
            if command(session,'if test -f /tmp/skillsbench-official/ready; then echo READY; else echo PREPARING; fi').strip()=='READY':break
            time.sleep(10)
        else:raise RuntimeError('Official VM setup timed out')
    runtime_cache=os.environ.get('SKILLSBENCH_AGENT_RUNTIME_CACHE')
    if runtime_cache:
        upload(session,Path(runtime_cache),'/tmp/official-agent-runtime-round320.tar.gz')
        command(session,'sudo tar -xzf /tmp/official-agent-runtime-round320.tar.gz -C /',timeout=90)
        mount_script='''from pathlib import Path
p=Path('/tmp/skillsbench-official/env/lib/python3.13/site-packages/benchflow/sandbox/_compose_files/docker-compose-base.yaml')
text=p.read_text()
mount='      - /opt/benchflow:/opt/benchflow\\n'
if mount not in text:
    if '    volumes:\\n' not in text:raise RuntimeError('Compose runtime volume insertion point missing')
    backup=p.with_suffix('.before-round320.yaml')
    if not backup.exists():backup.write_text(text)
    p.write_text(text.replace('    volumes:\\n','    volumes:\\n'+mount))
'''
        session.file_system.write_file('/tmp/skillsbench-runtime-mount-round320.py',mount_script)
        command(session,'sudo python3 /tmp/skillsbench-runtime-mount-round320.py; test -x /opt/benchflow/bin/claude-agent-acp')
    task_archive=Path(os.environ.get('SKILLSBENCH_TASK_ARCHIVE',str(D/'tasks.tar.gz')))
    from power_agent.skills_task_payload_round410 import uses_task_payloads
    if not uses_task_payloads(task_archive):
        upload(session,task_archive,'/tmp/skillsbench-official-tasks.tar.gz')
        command(session,'tar -xzf /tmp/skillsbench-official-tasks.tar.gz -C /tmp/skillsbench-official',timeout=90)
    if reuse:
        config=D/'vm_relay_private.json'
    else:
        upload(session,Path(os.environ.get('SKILLSBENCH_VM_RELAY_SCRIPT',str(ROOT/'scripts/skillsbench_vm_relay_round310.py'))),'/tmp/skillsbench-official/relay.py')
        # The relay loads its authentication key once at process startup.
        # A relinquished VM must restart that server when its new owner rotates the key.
        command(session,"pkill -f '^python3 /tmp/skillsbench-official/relay.py$' || true")
        key=uuid.uuid4().hex;session.file_system.write_file('/tmp/skillsbench-official/relay.key',key+'\n')
        command(session,'nohup python3 /tmp/skillsbench-official/relay.py >/tmp/skillsbench-official/relay.log 2>&1 < /dev/null & echo $!')
        link=session.get_link(protocol_type='https',port=18811)
        if not link.success:raise RuntimeError('AgentBay private relay link failed')
        config=D/'private'/f'{identifier}.json';config.parent.mkdir(exist_ok=True)
        config.write_text(json.dumps(dict(session_id=session.session_id,url=link.data,key=key,model_gateway=model_gateway or 'http://127.0.0.1:18810')));config.chmod(0o600)
    for _ in range(2):
        child=subprocess.Popen([RELAY_PYTHON,str(ROOT/'scripts/skillsbench_relay_worker_round310.py'),'--config',str(config)],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=(D/'relay-workers.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
        relay_children.append((identifier,child))
        from scripts.background_processes_round457 import track
        track(child)

def run_task(session,row,attempt):
    ensure_runtime_space(session)
    from power_agent.skills_installer_registry_round418 import ensure_installer_registry, ensure_download_proxy
    ensure_download_proxy(session,command,D)
    ensure_installer_registry(session,command)
    # Failed npm upgrades leave a nonempty rename destination in reused VMs.
    # Remove only the abandoned staging directories before the official install.
    command(session, "sudo find /opt/benchflow/js-agents/lib/node_modules/@agentclientprotocol "
            "-mindepth 1 -maxdepth 1 -type d -name '.claude-agent-acp-*' -exec rm -rf -- {} +")
    arm=row['arm'];task=row['task'];tag=os.environ.get('SKILLSBENCH_RUN_TAG','');remote=f'/tmp/skillsbench-official/jobs/{tag+"-" if tag else ""}{arm}-{task}-a{attempt}'
    local=D/'trials'/arm/task/f'attempt{attempt}';local.mkdir(parents=True,exist_ok=True)
    path='/tmp/skillsbench-official/tasks/'+task
    cmd=['sudo','env','PATH=/tmp/skillsbench-official/env/bin:/usr/local/bin:/usr/bin:/bin','OPENAI_API_KEY=EMPTY','ANTHROPIC_API_KEY=EMPTY','PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple/','UV_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple/','NPM_CONFIG_REGISTRY=https://registry.npmmirror.com','/tmp/skillsbench-official/env/bin/bench','eval','run','--tasks-dir',path,'--agent','claude-agent-acp','--model','vllm/'+os.environ.get('SKILLSBENCH_SERVED_MODEL','Qwen/Qwen3.5-35B-A3B'),'--sandbox','docker','--concurrency','1','--jobs-dir',remote,'--skill-mode','with-skill','--skills-dir',path+'/environment/skills','--agent-env',f'BENCHFLOW_PROVIDER_BASE_URL=http://127.0.0.1:18811/{arm}/{task}/v1','--agent-env','BENCHFLOW_PROVIDER_API_KEY=EMPTY','--agent-env','NPM_CONFIG_REGISTRY=https://registry.npmmirror.com']
    cmd+=['--agent-env','PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple/','--agent-env','UV_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple/','--agent-env','UV_DEFAULT_INDEX=https://mirrors.huaweicloud.com/repository/pypi/simple/']
    cmd+=['--agent-env','NO_PROXY='+INTERNAL_NO_PROXY,'--agent-env','no_proxy='+INTERNAL_NO_PROXY]
    if os.environ.get('SKILLSBENCH_RELIABLE_DOWNLOADS')=='1':
        # BuildKit obtains registry auth in the Docker CLI process as well as
        # the daemon. Both need the working host-side download proxy.
        cmd[2:2]=['HTTP_PROXY=http://127.0.0.1:18831','HTTPS_PROXY=http://127.0.0.1:18831',
                  'NO_PROXY='+INTERNAL_NO_PROXY,'http_proxy=http://127.0.0.1:18831',
                  'https_proxy=http://127.0.0.1:18831','no_proxy='+INTERNAL_NO_PROXY,'GODEBUG=http2client=0']
    shell='unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy; '+shlex.join(cmd)+'; echo $? > '+remote+'.rc'
    command(session,'mkdir -p /tmp/skillsbench-official/jobs')
    launch=local/'launch.json'
    if launch.exists():
        launched=json.loads(launch.read_text());pid=launched['remote_pid']
        if launched['session_id']!=session.session_id:
            raise RuntimeError('Attempt was launched on another VM; start a new attempt before resuming')
        original=launched['command'];remote=original[original.index('--jobs-dir')+1]
    else:
        pid=command(session,'nohup setsid bash -c '+shlex.quote(shell)+' > '+remote+'.log 2>&1 < /dev/null & echo $!').strip()
        launched=dict(at=now(),session_id=session.session_id,command=cmd,remote_pid=pid)
        save(str(local.relative_to(D)/'launch.json'),launched)
    elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(launched['at'])).total_seconds()
    deadline=time.monotonic()+max(0,row['agent_timeout_sec']+row['verifier_timeout_sec']+2400-elapsed)
    while time.monotonic()<deadline:
        result=command(session,'if test -f '+remote+'.rc; then cat '+remote+'.rc; '
            'elif test -n "$(sudo docker ps --filter label=com.docker.compose.project --format "{{.Names}}")"; '
            'then echo RUNNING_CONTAINER; else echo RUNNING_BUILD; fi',attempts=3).strip()
        if result not in ('RUNNING_CONTAINER','RUNNING_BUILD'):break
        stage='task_container_running' if result=='RUNNING_CONTAINER' else 'environment_build'
        if row.get('execution_stage')!=stage:
            with LOCK:
                row['execution_stage']=stage
                workers.setdefault(row.get('worker','unknown'),{})['execution_stage']=stage
                update()
        # The official subprocess buffers build output. An unchanged runner
        # log is not evidence of a stuck Maven/pip build; retain the declared
        # task/build deadlines instead of killing active build processes.
        time.sleep(20)
    else:
        command(session,'sudo kill -TERM -- -'+pid+' 2>/dev/null || true')
        result='host_wallclock_timeout'
    command(session,'sudo sh -c '+shlex.quote('mkdir -p '+remote+'; cp '+remote+'.log '+remote+'/runner.log; tar -czf '+remote+'.tar.gz -C '+remote+' .; chmod 644 '+remote+'.tar.gz'),timeout=90)
    download_trial_archive(session,remote+'.tar.gz',local/'artifacts.tar.gz')
    extract_trial_archive(local)
    return collect_trial_outcome(local,task,result)

def download_trial_archive(session,remote,destination):
    """Keep the exact result archive when the filesystem download API fails."""
    try:
        transfer=session.file_system.download_file(remote_path=remote,local_path=str(destination))
        if transfer.success:return
    except Exception:
        pass
    import base64
    size=int(command(session,'stat -c %s '+shlex.quote(remote),timeout=15).strip())
    temporary=destination.with_name(destination.name+'.download520')
    with temporary.open('wb') as output:
        for offset in range(0,size,32768):
            code=('import base64; f=open('+repr(remote)+',"rb"); '
                  'f.seek('+str(offset)+'); print(base64.b64encode(f.read(32768)).decode())')
            data=command(session,'python3 -c '+shlex.quote(code),timeout=30,attempts=3)
            output.write(base64.b64decode(data.strip(),validate=True))
    if temporary.stat().st_size!=size:raise RuntimeError('Official result archive transfer was incomplete')
    temporary.replace(destination)

def extract_trial_archive(local):
    links=[]
    def archive_filter(member,destination):
        # Preserve verifier-created links in the original archive and metadata;
        # only regular artifacts need materializing to read the official result.
        if member.issym() or member.islnk():
            links.append(dict(name=member.name,target=member.linkname))
            return None
        return tarfile.data_filter(member,destination)
    with tarfile.open(local/'artifacts.tar.gz') as tar:
        tar.extractall(local/'artifacts',filter=archive_filter)
    (local/'archived_links.json').write_text(json.dumps(links,ensure_ascii=False,indent=2)+'\n')

def collect_trial_outcome(local,task,result):
    results=[]
    for p in (local/'artifacts').rglob('result.json'):
        obj=json.loads(p.read_text())
        if obj.get('task_name')==task or obj.get('rewards') is not None:results.append((p,obj))
    valid=False;reward=None;error=None;test_summary=None;test_pass_fraction=None
    if results:
        p,out=max(results,key=lambda pair:pair[1].get('finished_at') or '')
        rewards=out.get('rewards');error=out.get('error') or out.get('verifier_error')
        if isinstance(rewards,dict):
            value=rewards.get('reward')
            if value is None and len(rewards)==1:value=next(iter(rewards.values()))
            if isinstance(value,(int,float)) and 0<=value<=1 and not out.get('verifier_error') and (not out.get('error') or out.get('error_category') in ('timeout','idle_timeout')):
                valid=True;reward=value
        save(str(local.relative_to(D)/'official_result.json'),out)
        ctrf=p.parent/'verifier/ctrf.json'
        if ctrf.exists():
            test_summary=json.loads(ctrf.read_text())['results']['summary']
            if test_summary.get('tests'):test_pass_fraction=test_summary['passed']/test_summary['tests']
        else:
            setup_error=verifier_setup_error(p.parent)
            if setup_error:valid=False;reward=None;error=setup_error
    outcome=dict(valid=valid,reward=reward,error=error,attempt_directory=str(local),process_exit=result,test_summary=test_summary,test_pass_fraction=test_pass_fraction)
    save(str(local.relative_to(D)/'outcome.json'),dict(at=now(),**outcome,official_artifacts=str(local/'artifacts')))
    return outcome

def verifier_setup_error(artifacts):
    for path in Path(artifacts).rglob('test-stdout.txt'):
        text=path.read_text()
        if 'uvx: command not found' in text or 'pytest: command not found' in text:
            return 'Verifier dependency setup failed; tests did not run (missing uvx/pytest).'
    return None

def worker(arm,index):
    identifier=f'{arm}-{index}';client=AgentBay();session=None
    with LOCK:workers[identifier]=dict(phase='preparing');update()
    try:
        session=create_vm(client,arm,index)
        with LOCK:workers[identifier].update(session_id=session.session_id,phase='installing_official_runtime');update()
        bootstrap(session,identifier)
        with LOCK:workers[identifier].update(phase='ready_waiting_for_pilot');update()
        proof=D/'pilot_protocol_passed.json'
        while not proof.exists():
            command(session,'echo READY')
            time.sleep(20)
        with LOCK:
            pilot=json.loads(proof.read_text())['trials']
            for row in manifest['rows']:
                if row['task']=='3d-scan-calc':row.update(phase='terminal',valid=pilot[row['arm']]['valid'],reward=pilot[row['arm']]['reward'],official_artifacts=pilot[row['arm']]['official_artifacts'])
            update()
        while True:
            with LOCK:
                row=next((r for r in manifest['rows'] if r['arm']==arm and r['phase']=='queued'),None)
                if row is None:break
                row.update(phase='running',worker=identifier,started_at=now());workers[identifier].update(phase='running',task=row['task']);update()
            for attempt in (1,2):
                outcome=run_task(session,row,attempt)
                with LOCK:row.setdefault('attempts',[]).append(outcome);update()
                if outcome['valid']:break
            with LOCK:row.update(phase='terminal',finished_at=now(),**{k:outcome[k] for k in ('valid','reward','error')});update()
            command(session,'sudo docker container prune -f >/dev/null; true # Preserve prebuilt task images',timeout=90)
        with LOCK:workers[identifier].update(phase='finished');update()
    except Exception as exc:
        with LOCK:
            workers[identifier].update(phase='infrastructure_error',error=str(exc)[:1500])
            for row in manifest['rows']:
                if row.get('worker')==identifier and row['phase']=='running':row.update(phase='infrastructure_error',valid=False,error=str(exc)[:1500])
            update()
    finally:
        for owner,child in relay_children:
            if owner==identifier and child.poll() is None:child.terminate()
        if session is not None:
            try:client.delete(session)
            except Exception:pass

def main():
    save('controller_launch.json',dict(at=now(),pid=os.getpid(),policy='Official BenchFlow0.6.3, native Claude Code ACP,4 VM workers per arm'))
    archive=D/'tasks.tar.gz'
    if not archive.exists():
        with tarfile.open(archive,'w:gz',compresslevel=1) as tar:tar.add('/cpfs01/pnx/skillsbench/tasks',arcname='tasks')
    with LOCK:update()
    # Prepare workers in parallel; generation waits for a genuine official pilot result.
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        jobs=[executor.submit(worker,arm,index) for arm in ('base','thought05') for index in range(4)]
        for job in jobs:job.result()
    with LOCK:update()
    save('admission_finished.json',dict(at=now(),resource_blocked=sum(r['phase']=='resource_blocked' for r in manifest['rows']),queued=sum(r['phase']=='queued' for r in manifest['rows'])))

if __name__=='__main__':main()
