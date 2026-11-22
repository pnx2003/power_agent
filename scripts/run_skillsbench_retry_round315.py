"""Reprovision workers and retry only missing SkillsBench outcomes."""
import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import threading
import fcntl
import socket
import urllib.request
import itertools

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts.background_processes_round457 import track
MAX_WORKERS_PER_ARM=int(os.environ.get('SKILLSBENCH_VM_WORKERS_PER_ARM','12'))
os.environ['SKILLSBENCH_CONCURRENCY_PER_ARM']=str(MAX_WORKERS_PER_ARM)
from power_agent.agentbay_key_pool_round395 import install as install_agentbay_key_pool_round395
install_agentbay_key_pool_round395()
from scripts import run_skillsbench_corrected_round312 as runner
base=runner.base;D=runner.D
from power_agent.skills_cached_image_round394 import install as install_cached_image_round394
install_cached_image_round394(base)

RETRY_TAG=os.environ.get('SKILLSBENCH_RETRY_TAG','round315')
os.environ['SKILLSBENCH_RUN_TAG']=RETRY_TAG
PILOT_WORKER=os.environ.get('SKILLSBENCH_PILOT_WORKER','base-1')
STATE=json.loads((D/'retry_controller_round315.json').read_text()) if (D/'retry_controller_round315.json').exists() else dict(at=base.now(),phase='preparing',workers={})
PREPARATIONS=threading.Semaphore(int(os.environ.get('SKILLSBENCH_VM_PREPARATIONS','8')))
os.environ['SKILLSBENCH_DOWNLOAD_PROXY_PORT']='18849'
os.environ['SKILLSBENCH_ON_DEMAND_TASKS']='1'

def ensure_asset_proxy():
    # A new port keeps active transfers on the previous proxy undisturbed.
    with open('/tmp/skillsbench-assets-round408.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with socket.socket() as stream:
            if stream.connect_ex(('127.0.0.1',18849))==0:return
        with (D/'asset-proxy-round408.log').open('a') as log:
            child=subprocess.Popen([base.RELAY_PYTHON,str(ROOT/'scripts/skills_runtime_proxy_round408.py'),'--port','18849'],
                cwd=ROOT,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
        track(child)
        for _ in range(100):
            with socket.socket() as stream:
                if stream.connect_ex(('127.0.0.1',18849))==0:return
            if child.poll() is not None:raise RuntimeError('Resumable asset proxy exited')
            time.sleep(.1)
        raise RuntimeError('Resumable asset proxy did not start')

class AdoptedTunnel:
    def __init__(self,pid):self.pid=pid
    def terminate(self):
        try:os.kill(self.pid,15)
        except ProcessLookupError:pass

def existing_tunnel(session_id):
    binaries={str(D/'runtime/chisel').encode()}
    if os.environ.get('SKILLSBENCH_REUSE_RUN_DIR'):
        binaries.add(str(Path(os.environ['SKILLSBENCH_REUSE_RUN_DIR'])/'runtime/chisel').encode())
    for directory in filter(None,os.environ.get('SKILLSBENCH_REUSE_TUNNEL_DIRS','').split(',')):
        binaries.add(str(Path(directory)/'runtime/chisel').encode())
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args=path.read_bytes().split(b'\0')
            if binaries.intersection(args) and b'client' in args and any(session_id.encode() in arg for arg in args):
                return AdoptedTunnel(int(path.parent.name))
        except (FileNotFoundError,ProcessLookupError,PermissionError):pass

def checkpoint():base.save('retry_controller_round315.json',STATE)

def download_tunnel(session,identifier):
    base.upload(session,D/'runtime/chisel','/tmp/skillsbench-chisel')
    private=json.loads((D/'private/network_proxy_round315.json').read_text())
    auth=private['username']+':'+private['password']
    session.file_system.write_file('/tmp/skillsbench-chisel-auth.json',json.dumps({auth:['R:0.0.0.0:18831']}))
    base.command(session,'chmod 700 /tmp/skillsbench-chisel; chmod 600 /tmp/skillsbench-chisel-auth.json; pgrep -f "^/tmp/skillsbench-chisel server" >/dev/null || nohup /tmp/skillsbench-chisel server --port 18830 --reverse --authfile /tmp/skillsbench-chisel-auth.json >/tmp/skillsbench-chisel.log 2>&1 < /dev/null & echo $!')
    link=session.get_link(protocol_type='https',port=18830)
    if not link.success:raise RuntimeError('Download tunnel link unavailable')
    env=dict(os.environ)
    for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):env.pop(k,None)
    logpath=D/'private'/f'{identifier}-download-tunnel.log';logpath.touch(mode=0o600,exist_ok=True)
    target_port=os.environ.get('SKILLSBENCH_DOWNLOAD_PROXY_PORT','18844')
    child=subprocess.Popen([str(D/'runtime/chisel'),'client','--auth',auth,link.data,'R:0.0.0.0:18831:127.0.0.1:'+target_port],
        cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=logpath.open('a'),stderr=subprocess.STDOUT,start_new_session=True)
    track(child)
    for _ in range(20):
        result=base.command(session,"curl -x http://127.0.0.1:18831 -I -s --max-time 4 http://skillsbench-runtime.local/verifier-tools.tar.gz | head -1",timeout=8)
        if '200' in result:return child
        if child.poll() is not None:break
        time.sleep(1)
    child.terminate()
    child.wait(timeout=10)
    raise RuntimeError('Download reverse tunnel did not become ready')

def prepare_and_run(arm,index):
    identifier=f'{arm}-{index}';client=base.AgentBay();session=None;tunnel=None
    with base.LOCK:
        previous=dict(STATE['workers'].get(identifier,{}))
        previous.pop('error',None)
        previous.pop('retained_for_retry',None)
        STATE['workers'][identifier]=dict(previous,phase='allocating');checkpoint()
    try:
        if (D/'stop_new_tasks_round433.json').exists() and not any(
                r.get('worker')==identifier and r['phase']=='running' for r in base.manifest['rows']):
            with base.LOCK:STATE['workers'][identifier].update(phase='drained_duplicate');checkpoint()
            return
        from power_agent.experiment_priority_round376 import defer
        job_path=D/'job.json'
        job=json.loads(job_path.read_text()) if job_path.exists() else {}
        if defer(job.get('policy'),job.get('seed',111)) and not any(
                r.get('worker')==identifier and r['phase']=='running' for r in base.manifest['rows']):
            with base.LOCK:STATE['workers'][identifier].update(phase='deferred_primary_priority');checkpoint()
            return
        if RETRY_TAG=='round320' and identifier not in {'base-0','thought05-0'} and not any(
                r.get('worker')==identifier and r['phase']=='running' for r in base.manifest['rows']):
            with base.LOCK:STATE['workers'][identifier].update(phase='waiting_for_repair_pilot');checkpoint()
            while not (D/'repair_pilot_verified_round320.json').exists():time.sleep(5)
        with PREPARATIONS:
            # An allocator backing off must not occupy an environment-install slot.
            if previous.get('session_id'):
                from power_agent.skills_vm_pool_round376 import moved_elsewhere
                if moved_elsewhere(previous['session_id'],D):previous.pop('session_id')
            if previous.get('session_id'):
                try:session=client.get(previous['session_id']).session
                except Exception:
                    if os.environ.get('SKILLSBENCH_RETAIN_ALL_VMS')!='1':raise
                    session=None
            config=D/'private'/f'{identifier}.json'
            if session is not None and config.exists():
                relay_config=json.loads(config.read_text())
                if relay_config['session_id']==session.session_id:
                    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    try:
                        with opener.open(relay_config['url'].rstrip('/')+'/health',timeout=6) as response:
                            if response.status!=200:raise RuntimeError('Prepared worker relay is unavailable')
                    except (OSError,RuntimeError):
                        # Keep its original attempt records, but do not keep
                        # adopting a VM whose public relay is unreachable.
                        with base.LOCK:
                            STATE['workers'][identifier]['replaced_unreachable_session']=session.session_id
                            STATE['workers'][identifier].pop('session_id',None);checkpoint()
                        session=None
            if session is None:
                with base.LOCK:
                    previous_sid=STATE['workers'][identifier].pop('session_id',None)
                    if previous_sid:STATE['workers'][identifier]['replaced_missing_session']=previous_sid
                    checkpoint()
                session=base.create_vm(client,arm,index)
            base.ensure_runtime_space(session)
            with base.LOCK:STATE['workers'][identifier].update(phase='installing',session_id=session.session_id);checkpoint()
            tunnel=existing_tunnel(session.session_id)
            if tunnel:
                argv=Path(f'/proc/{tunnel.pid}/cmdline').read_bytes().split(b'\0')
                target=('R:0.0.0.0:18831:127.0.0.1:'+os.environ.get('SKILLSBENCH_DOWNLOAD_PROXY_PORT','18844')).encode()
                if target not in argv:tunnel.terminate();tunnel=None
            if tunnel and not any(r.get('worker')==identifier and r['phase']=='running' for r in base.manifest['rows']):
                try:
                    check=base.command(session,'curl --head --fail --silent --max-time 6 --proxy http://127.0.0.1:18831 http://skillsbench-runtime.local/verifier-tools.tar.gz -o /dev/null',timeout=10)
                except Exception:
                    tunnel.terminate();tunnel=None
            tunnel=tunnel or download_tunnel(session,identifier)
            with base.LOCK:STATE['workers'][identifier]['download_tunnel_pid']=tunnel.pid;checkpoint()
            runtime=False
            for _ in range(90):
                status=base.command(session,'if test -f /tmp/skillsbench-official/ready; then echo READY; elif pgrep -f "^bash /tmp/skillsbench-official-setup.sh" >/dev/null; then echo INSTALLING; else echo NEW; fi').strip()
                if status!='INSTALLING':runtime=status=='READY';break
                time.sleep(10)
            else:raise RuntimeError('Existing runtime installation did not finish')
            config=D/'private'/f'{identifier}.json'
            configured=runtime and config.exists() and json.loads(config.read_text())['session_id']==session.session_id
            if configured:
                # A ready runtime does not imply its old public relay is still
                # reachable. Refresh the server/link before adopting its jobs.
                relay_config=json.loads(config.read_text())
                base.command(session,"pgrep -f '^python3 /tmp/skillsbench-official/relay.py$' >/dev/null || "
                    'nohup python3 /tmp/skillsbench-official/relay.py >/tmp/skillsbench-official/relay.log 2>&1 < /dev/null & echo $!')
                link=session.get_link(protocol_type='https',port=18811)
                if not link.success:raise RuntimeError('Could not refresh prepared worker relay link')
                relay_config['url']=link.data
                relay_config['model_gateway']=os.environ.get('SKILLSBENCH_NEW_WORKER_GATEWAY',relay_config['model_gateway'])
                config.write_text(json.dumps(relay_config));config.chmod(0o600)
            if os.environ.get('SKILLSBENCH_RETAIN_ALL_VMS')=='1':
                # A finished campaign job relinquishes its relay consumers;
                # only the new job may consume this VM's transport queue.
                for path in Path('/proc').glob('[0-9]*/cmdline'):
                    try:
                        argv=path.read_bytes().split(b'\0')
                        if not any(a.endswith(b'/skillsbench_relay_worker_round310.py') for a in argv):continue
                        index=argv.index(b'--config')+1
                        old_config=Path(os.fsdecode(argv[index]))
                        if json.loads(old_config.read_text())['session_id']==session.session_id:
                            os.kill(int(path.parent.name),15)
                    except (FileNotFoundError,ProcessLookupError):pass
            if not configured:base.bootstrap(session,identifier,prepared_runtime=runtime,
                model_gateway=os.environ.get('SKILLSBENCH_NEW_WORKER_GATEWAY'))
            overrides=D/'environment_overrides_round320'
            if os.environ.get('SKILLSBENCH_RELIABLE_DOWNLOADS')=='1' and os.environ.get('SKILLSBENCH_ON_DEMAND_TASKS')!='1' and overrides.exists() and not any(
                    r.get('worker')==identifier and r['phase']=='running' for r in base.manifest['rows']):
                for source in overrides.rglob('Dockerfile'):
                    session.file_system.write_file('/tmp/skillsbench-official/'+str(source.relative_to(overrides)),source.read_text())
            base.upload(session,ROOT/'scripts/skills_build_transports_round398.py','/tmp/skills-build-transports-round398.py')
            base.command(session,'sudo python3 /tmp/skills-build-transports-round398.py',timeout=60)
            # Docker supplies these proxy values to builds and task containers.
            proxy='http://172.17.0.1:18831'
            session.file_system.write_file('/tmp/skillsbench-docker-config.json',json.dumps(dict(proxies=dict(default=dict(httpProxy=proxy,httpsProxy=proxy,noProxy=base.INTERNAL_NO_PROXY)))))
            base.command(session,'sudo mkdir -p /root/.docker; sudo cp /tmp/skillsbench-docker-config.json /root/.docker/config.json; sudo chmod 600 /root/.docker/config.json')
            if os.environ.get('SKILLSBENCH_RELIABLE_DOWNLOADS')=='1' and not any(
                    r.get('worker')==identifier and r['phase']=='running' for r in base.manifest['rows']):
                # Pull original images from Docker Hub through the working proxy,
                # avoiding mirrors that returned truncated BugSwarm layers.
                session.file_system.write_file('/tmp/skillsbench-daemon-round320.json',json.dumps({
                    'max-concurrent-downloads':3,'registry-mirrors':['http://skillsbench-registry.local']}))
                session.file_system.write_file('/tmp/skillsbench-docker-proxy.conf',
                    '[Service]\nEnvironment="HTTP_PROXY=http://127.0.0.1:18831"\n'
                    'Environment="HTTPS_PROXY=http://127.0.0.1:18831"\n'
                    'Environment="NO_PROXY=localhost,127.0.0.1"\nEnvironment="GODEBUG=http2client=0"\n')
                base.command(session,'sudo cp /tmp/skillsbench-daemon-round320.json /etc/docker/daemon.json; '
                    'sudo mkdir -p /etc/systemd/system/docker.service.d; '
                    'sudo cp /tmp/skillsbench-docker-proxy.conf /etc/systemd/system/docker.service.d/proxy.conf; '
                    'sudo systemctl daemon-reload; sudo systemctl restart docker',timeout=60)
            resources=json.loads(base.command(session,"python3 -c 'import os,json; m={l.split()[0].rstrip(\":\"):int(l.split()[1]) for l in open(\"/proc/meminfo\")}; print(json.dumps(dict(cpus=os.cpu_count(),ram_mb=m[\"MemTotal\"]//1024,swap_mb=m[\"SwapTotal\"]//1024)))'"))
            record=dict(worker=identifier,session_id=session.session_id,success=True,cpus=resources['cpus'],
                memory_mb=resources['ram_mb']+resources['swap_mb']-2048)
        with base.LOCK:STATE['workers'][identifier].update(phase='ready',download_tunnel_pid=tunnel.pid);checkpoint()
        # ClawArena finishes its current run before SkillsBench uses the same model slots.
        while not (ROOT/'artifacts/clawarena_team_paired_round314_20261019/terminal.json').exists():
            base.command(session,'true');time.sleep(20)
        if RETRY_TAG=='round318':
            if identifier==PILOT_WORKER:record['initial_task']=os.environ.get('SKILLSBENCH_PILOT_TASK','bike-rebalance')
            else:
                with base.LOCK:STATE['workers'][identifier].update(phase='waiting_for_pilot');checkpoint()
                while not (D/'model_route_verified_round318.json').exists():
                    base.command(session,'true');time.sleep(10)
        with base.LOCK:
            STATE['phase']='running' if RETRY_TAG!='round318' or (D/'model_route_verified_round318.json').exists() else 'verifying_model_route'
            STATE['workers'][identifier].update(phase='running');checkpoint()
        if RETRY_TAG=='round320':
            pilots={'base-0':'data-to-d3','thought05-0':'court-form-filling'}
            if identifier in pilots:record['initial_task']=pilots[identifier]
            elif not any(r.get('worker')==identifier and r['phase']=='running' for r in base.manifest['rows']):
                with base.LOCK:STATE['workers'][identifier].update(phase='waiting_for_repair_pilot');checkpoint()
                while not (D/'repair_pilot_verified_round320.json').exists():
                    base.command(session,'true',attempts=3);time.sleep(10)
        runner.worker(record,session=session)
        if base.workers.get(identifier,{}).get('phase')=='infrastructure_error':
            raise RuntimeError(base.workers[identifier].get('error','SkillsBench worker transport failed'))
        with base.LOCK:STATE['workers'][identifier].update(phase='finished');checkpoint()
    except Exception as exc:
        if session is not None and 'Skills VM has less than 4 GiB free' in str(exc):
            # Cache collection already ran. Replace this exhausted exclusive VM
            # rather than retrying the same unwritable disk indefinitely.
            exhausted=session.session_id
            if tunnel:tunnel.terminate();tunnel=None
            try:client.delete(session)
            except Exception:pass
            session=None
            with base.LOCK:
                STATE['workers'][identifier].pop('session_id',None)
                STATE['workers'][identifier]['replaced_exhausted_session']=exhausted
                checkpoint()
        with base.LOCK:STATE['workers'][identifier].update(phase='failed',error=str(exc)[:1000]);checkpoint()
    finally:
        preserve=bool(session and (os.environ.get('SKILLSBENCH_RETAIN_ALL_VMS')=='1' or os.environ.get('SKILLSBENCH_KEEP_RETRY_VMS')=='1' and any(
            r.get('worker')==identifier and not r.get('valid') and r['phase']!='resource_blocked'
            for r in base.manifest['rows'])))
        if preserve:
            with base.LOCK:
                STATE['workers'][identifier]['retained_for_retry']=True;checkpoint()
        if tunnel and not preserve:tunnel.terminate()
        if session and not preserve:
            try:client.delete(session)
            except Exception:pass

def prepare_with_retry(arm, index):
    """Retry failed infrastructure preparation without dropping a worker slot."""
    identifier = f'{arm}-{index}'
    for preparation_attempt in itertools.count():
        prepare_and_run(arm, index)
        from power_agent.skills_worker_retry_round411 import reopen_worker_failures
        with base.LOCK:
            if STATE['workers'].get(identifier, {}).get('phase') == 'failed':
                # Preparation can fail before runner.worker takes ownership.
                # Release that worker's stale running rows for infrastructure
                # recovery; completed outcomes, including zero, stay final.
                for row in base.manifest['rows']:
                    if row.get('worker') == identifier and not row.get('valid') and row['phase'] == 'running':
                        row.update(phase='infrastructure_error', error=STATE['workers'][identifier].get('error'))
            reopened=reopen_worker_failures(base.manifest['rows'],identifier)
            pending=any(r['arm']==arm and r['phase']=='queued' for r in base.manifest['rows'])
            base.update()
        if STATE['workers'].get(identifier, {}).get('phase') != 'failed' and not reopened:return
        if not pending:return
        time.sleep(min(60,10*(preparation_attempt+1)))


def main():
    ensure_asset_proxy()
    # Once after the TLS/archive transport repair, reopen only invalid
    # infrastructure outcomes. Valid zero scores remain final results.
    for row in base.manifest['rows']:
        if not row.get('valid') and row.get('phase') in ('terminal','infrastructure_error') and not row.get('environment_retry_round405'):
            row.update(phase='queued',environment_retry_round405=True,
                attempt_limit=len(row.get('attempts',[]))+2,error=None)
    backup=D/'manifest_before_retry_round315.json'
    if not backup.exists():
        base.save(backup.name,base.manifest)
        for row in base.manifest['rows']:
            if row['phase']=='terminal' and not row.get('valid'):
                row.update(phase='queued',retry_round='round315',attempt_limit=len(row.get('attempts',[]))+2)
        if (D/'progress.json').exists():
            base.save('progress_before_retry_round315.json',json.loads((D/'progress.json').read_text()))
        base.update()
    for row in base.manifest['rows']:
        if row['phase']=='resource_blocked' and row['cpus']<=4 and row['memory_mb']<=10240:
            row.update(phase='queued',retry_round='round315',attempt_limit=2,reason=None,
                host_memory_policy='Original container memory limit; host RAM plus existing swap, with 2GB reserved for host')
    base.update()
    STATE.update(at=base.now(),pid=os.getpid(),retry_tag=RETRY_TAG,queued=sum(r['phase']=='queued' for r in base.manifest['rows']),
        resource_blocked=sum(r['phase']=='resource_blocked' for r in base.manifest['rows']),
        policy='Preserve all valid outcomes; same official tasks/timeouts; Docker downloads use the working workspace network proxy')
    checkpoint()
    targets=[]
    for arm in ('base','thought05'):
        active={r['worker'] for r in base.manifest['rows'] if r['arm']==arm and r['phase']=='running'}
        queued=0 if (D/'stop_new_tasks_round433.json').exists() else sum(r['arm']==arm and r['phase']=='queued' for r in base.manifest['rows'])
        selected=set(active)
        for index in range(MAX_WORKERS_PER_ARM):
            if len(selected)>=min(MAX_WORKERS_PER_ARM,len(active)+queued):break
            selected.add(f'{arm}-{index}')
        targets.extend(sorted(selected))
    STATE['worker_targets']=targets;checkpoint()
    # A worker that temporarily sees an empty queue may finish before another
    # worker releases an infrastructure failure. Refill capacity until every
    # task is final, rather than submitting each worker identifier only once.
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1,len(targets))) as pool:
        futures={};last_start={}
        while True:
            for future,name in list(futures.items()):
                if future.done():future.result();del futures[future]
            busy=set(futures.values())
            with base.LOCK:
                active={r.get('worker') for r in base.manifest['rows'] if r['phase']=='running'}
                pending={arm:sum(r['arm']==arm and r['phase']=='queued' for r in base.manifest['rows']) for arm in ('base','thought05')}
                draining=(D/'stop_new_tasks_round433.json').exists()
            for name in targets:
                arm,index=name.rsplit('-',1)
                if name in busy or time.monotonic()-last_start.get(name,0)<10:continue
                if name not in active and (draining or pending[arm]<=0):continue
                futures[pool.submit(prepare_with_retry,arm,int(index))]=name
                last_start[name]=time.monotonic();pending[arm]=max(0,pending[arm]-1)
            if not futures:
                if draining or not any(pending.values()):break
                time.sleep(1)
            else:concurrent.futures.wait(futures,timeout=5,return_when=concurrent.futures.FIRST_COMPLETED)
    with base.LOCK:
        for row in base.manifest['rows']:
            if row['phase']=='queued':
                if (D/'stop_new_tasks_round433.json').exists():
                    row.update(phase='deferred_duplicate',admission_reason='Reuse historical control; additional seeds deferred by user.')
                    continue
                row.update(phase='infrastructure_error',valid=False,reward=None,
                    error=row.get('error') or 'No worker admitted this task before the retry batch ended.')
        base.update();STATE.update(phase='finished',finished_at=base.now());checkpoint()
    base.save('admission_finished_retry_round315.json',dict(at=base.now()))

if __name__=='__main__':main()
