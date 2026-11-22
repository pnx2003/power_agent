"""Run one DLC pack against its own model, preserving original official grades."""
import argparse
import copy
import fcntl
import json
import os
import re
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign
from scripts import run_terminal_research_round335 as terminal
from scripts.export_dlc_late_round353 import completed_units

DEFAULT_ROOT=campaign.D


def local_environment(folder,run_dir,model_base):
    env=campaign.environment(folder)
    env.update(SKILLSBENCH_BACKEND_ALLOWLIST=model_base,SKILLSBENCH_REQUIRE_READY_PRIMARY='1',
        SKILLSBENCH_READINESS_FILES=str(run_dir/'backend_readiness_dlc353.json'),
        RESEARCH_BACKGROUND_JOB='1',RESEARCH_VM_WORKERS='8',LITELLM_LOCAL_MODEL_COST_MAP='True')
    return env


def wait_model(model_base,model_pid=None,timeout=3600):
    deadline=time.monotonic()+timeout
    with campaign.httpx.Client(trust_env=False,timeout=5) as client:
        while time.monotonic()<deadline:
            if model_pid:
                from scripts.shared_endpoint_actor_reservations import process_live
                if not process_live(model_pid):raise RuntimeError('The SGLang process exited before readiness; inspect sglang.log')
            try:
                response=client.get(model_base+'/model_info');response.raise_for_status();data=response.json()
                if 'Qwen3.5-35B-A3B' not in data.get('model_path',''):raise RuntimeError('The endpoint serves a different model')
                return data
            except campaign.httpx.HTTPError:time.sleep(5)
    raise TimeoutError('SGLang did not become ready within one hour')


def write_readiness(run_dir,model_base):
    campaign.write(run_dir/'backend_readiness_dlc353.json',dict(phase='ready',backend=model_base,checked_at_epoch=time.time()))


def configure(pack,run_dir,gateway_port):
    original=Path(pack['campaign_root']);run_dir.mkdir(parents=True,exist_ok=True)
    for name in ['inventory.json','skills_template.json','assets']:
        path=run_dir/name
        if not path.exists():path.symlink_to(original/name)
    campaign.D=run_dir;campaign.PORT=gateway_port;campaign.PYTHON=Path(sys.executable)
    return original


def prepare_skills(folder,job,original,run_dir,previous):
    templates={r['task']:r for r in json.loads((original/'skills_template.json').read_text())}
    path=folder/'manifest.json';marker=folder/'dlc_skills_prepared_round353.json'
    if not path.exists():
        rows=[dict({k:templates[t][k] for k in ['task','task_path','cpus','memory_mb','agent_timeout_sec','verifier_timeout_sec']},
            arm='thought05',phase='queued',valid=False,reward=None,attempts=[],attempt_limit=2) for t in job['tasks']]
        campaign.write(path,dict(rows=rows,run=str(folder),concurrency_per_arm=8,adapter='Corrected original harness; DLC353 transport'))
    rows=json.loads(path.read_text())
    first=not marker.exists() or json.loads(marker.read_text())['hostname']!=socket.gethostname()
    if first:
        campaign.write(folder/'manifest_before_dlc_round353.json',rows)
        for row in rows['rows']:
            if not row.get('valid'):
                row.update(phase='queued',reward=None,attempt_limit=max(row.get('attempt_limit',2),len(row.get('attempts',[]))+2))
                row.pop('worker',None)
        campaign.write(path,rows)
        state=folder/'retry_controller_round315.json'
        if state.exists():campaign.write(folder/'retry_controller_before_dlc_round353.json',json.loads(state.read_text()))
        private=folder/'private';private.mkdir(exist_ok=True);private.chmod(0o700)
        archive=private/'before_dlc353';archive.mkdir(exist_ok=True)
        for old in private.glob('thought05-*.json'):old.replace(archive/old.name)
        workers={}
        prior=previous/'retry_controller_round315.json'
        if prior.exists():
            for name,record in json.loads(prior.read_text()).get('workers',{}).items():
                config=previous/'private'/(name+'.json')
                if name.startswith('thought05-') and config.exists() and record.get('session_id')==json.loads(config.read_text())['session_id']:
                    data=json.loads(config.read_text());data['model_gateway']=f'http://127.0.0.1:{campaign.PORT}'
                    campaign.write(private/config.name,data);workers[name]=dict(session_id=record['session_id'])
        campaign.write(state,dict(at=campaign.now(),phase='preparing',workers=workers))
        campaign.write(marker,dict(at=campaign.now(),hostname=socket.gethostname(),run_dir=str(run_dir)))
    for name,source in {'runtime':original/'assets/runtime','runtime.tar.gz':campaign.ASSETS/'runtime.tar.gz',
        'tasks.tar.gz':campaign.ASSETS/'tasks.tar.gz','tasks_repair_round320.tar.gz':campaign.ASSETS/'tasks_repair_round320.tar.gz',
        'official_agent_runtime_round320.tar.gz':campaign.ASSETS/'official_agent_runtime_round320.tar.gz',
        'environment_overrides_round320':campaign.ASSETS/'environment_overrides_round320'}.items():
        target=folder/name
        if not target.exists():target.symlink_to(source)
    private=folder/'private';private.mkdir(exist_ok=True);private.chmod(0o700)
    secret=private/'network_proxy_round315.json'
    if not secret.exists():
        import shutil
        shutil.copyfile(campaign.SKILLS/'private/network_proxy_round315.json',secret);secret.chmod(0o600)
    if not (folder/'manifest_before_retry_round315.json').exists():campaign.write(folder/'manifest_before_retry_round315.json',rows)


def run_one(pack,args,run_dir):
    original=configure(pack,run_dir/'job_controls'/args.one_job,args.gateway_port)
    job=copy.deepcopy(next(j for j in pack['jobs'] if j['id']==args.one_job))
    folder=original/'jobs'/job['id'];folder.mkdir(parents=True,exist_ok=True)
    with (folder/'execution_owner_round353.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if campaign.job_finished(folder,job):return
        owner=folder/'dlc_execution_round353.json'
        old_owner=json.loads(owner.read_text()) if owner.exists() else None
        manifest_path=folder/'terminal_manifest.json'
        if job['benchmark']=='terminalbench' and old_owner and old_owner['hostname']!=socket.gethostname() and manifest_path.exists():
            manifest=json.loads(manifest_path.read_text())
            for row in manifest['rows']:
                if row.get('pid'):row['previous_host_pid']=row.pop('pid')
            campaign.write(manifest_path,manifest)
        campaign.write(owner,dict(at=campaign.now(),hostname=socket.gethostname(),pid=os.getpid(),pack=pack['pack_id'],model_base=args.model_base))
        if job['benchmark']=='terminalbench':
            job.update(source_snapshot=str(original/'terminal_source_round348'),native_request_slot_admission=True,
                live_trial_limit=16,per_backend_live_trial_limit=16)
            manifest=folder/'terminal_manifest.json'
            if manifest.exists():
                rows=json.loads(manifest.read_text())['rows'];job['attempt_limit']=max(job.get('attempt_limit',3),max([sum(r['task']==t for r in rows) for t in job['tasks']])+1)
        campaign.write(folder/'job.json',job)
        import shutil
        shutil.copyfile(original/'inventory.json',folder/'inventory.json')
        env=local_environment(folder,run_dir,args.model_base)
        status=dict(pid=os.getpid(),phase='running',job=job['id'],benchmark=job['benchmark'],policy=job['policy'],planned_units=len(job['tasks']),completed_units=0)
        started=time.monotonic();gateway=None
        try:
            if job['benchmark']=='terminalbench':
                terminal.ready_states=lambda:[args.model_base]
                result=terminal.run_job(folder,job,env,status)
            else:
                if job['benchmark']=='skillsbench':prepare_skills(folder,job,original,run_dir,Path(args.previous_skills))
                gateway=campaign.gateway_start(folder,env);campaign.preflight(folder,job)
                result=(campaign.claw_job(folder,job,env,status) if job['benchmark']=='clawarena'
                    else campaign.skills_job(folder,job,env,Path(args.previous_skills),status))
            campaign.write(folder/'terminal.json',dict(at=campaign.now(),wall_seconds=time.monotonic()-started,**result))
        except KeyboardInterrupt:
            if job['benchmark']=='terminalbench':cleanup_terminal(folder)
            raise
        finally:
            if gateway and gateway.poll() is None:gateway.terminate();gateway.wait(timeout=30)


def cleanup_terminal(folder):
    from scripts.shared_endpoint_actor_reservations import process_live
    path=folder/'terminal_manifest.json'
    if not path.exists():return
    sessions=set();pids=[]
    for row in json.loads(path.read_text())['rows']:
        if not row.get('pid') or not process_live(row['pid']):continue
        outcome=Path(row['outcome'])
        if terminal.valid_outcome(outcome) is not None:continue
        log=outcome.parent/'trial.log'
        if log.exists():sessions.update(re.findall(r'\[agentbay\] session=(\S+)',log.read_text()))
        os.kill(row['pid'],signal.SIGTERM);pids.append(row['pid'])
    from dotenv import load_dotenv
    from agentbay import AgentBay
    from loguru import logger
    logger.remove();logger.disable('agentbay');load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(key,None)
    client=AgentBay();logger.disable('agentbay');receipts=[]
    for sid in sessions:
        try:
            found=client.get(sid);receipts.append(dict(session_id=sid,deleted=bool(client.delete(found.session).success) if found.success else True))
        except Exception as exc:receipts.append(dict(session_id=sid,error_type=type(exc).__name__))
    private=folder/'private';private.mkdir(exist_ok=True);private.chmod(0o700)
    campaign.write(private/'dlc_interruption_cleanup.json',dict(at=campaign.now(),pids=pids,receipts=receipts,ungraded_reward=None))


def cleanup_skills(pack,run_dir):
    from dotenv import load_dotenv
    from agentbay import AgentBay
    from loguru import logger
    logger.remove();logger.disable('agentbay');load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(key,None)
    sessions=set();original=Path(pack['campaign_root'])
    for job in pack['jobs']:
        folder=original/'jobs'/job['id'];marker=folder/'dlc_skills_prepared_round353.json';state=folder/'retry_controller_round315.json'
        if marker.exists() and state.exists() and json.loads(marker.read_text())['run_dir']==str(run_dir):
            sessions.update(v['session_id'] for v in json.loads(state.read_text()).get('workers',{}).values() if v.get('session_id'))
    receipts=[];client=AgentBay();logger.disable('agentbay')
    for sid in sessions:
        try:
            found=client.get(sid)
            receipts.append(dict(session_id=sid,deleted=bool(client.delete(found.session).success) if found.success else True))
        except Exception as exc:receipts.append(dict(session_id=sid,error_type=type(exc).__name__))
    campaign.write(run_dir/'private/worker_cleanup.json',dict(at=campaign.now(),receipts=receipts))


def run_pack(pack,args,run_dir):
    original=configure(pack,run_dir,args.gateway_port)
    with (run_dir/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print('Waiting for local Qwen model:',args.model_base,flush=True)
        info=wait_model(args.model_base,args.model_pid)
        campaign.write(run_dir/'model_info.json',info);write_readiness(run_dir,args.model_base)
        stopped=threading.Event()
        def keep_ready():
            while not stopped.wait(30):
                try:
                    with campaign.httpx.Client(trust_env=False,timeout=5) as client:
                        client.get(args.model_base+'/model_info').raise_for_status()
                    write_readiness(run_dir,args.model_base)
                except campaign.httpx.HTTPError:pass
        threading.Thread(target=keep_ready,daemon=True).start()
        private=run_dir/'private';private.mkdir(exist_ok=True);private.chmod(0o700)
        previous=run_dir/'fresh_skills_workers';previous.mkdir(exist_ok=True)
        campaign.write(previous/'retry_controller_round315.json',dict(workers={}))
        proxy=None;worker=None;failed=[];deadline=time.monotonic()+args.admission_hours*3600
        try:
            if any(j['benchmark']=='skillsbench' for j in pack['jobs']):
                with (private/'download_proxy.log').open('a') as log:
                    proxy=subprocess.Popen([sys.executable,str(ROOT/'scripts/dlc_download_proxy_round353.py'),
                        '--cache-dir',str(run_dir/'download_cache'),'--port','18844'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                for _ in range(180):
                    if proxy.poll() is not None:raise RuntimeError('DLC download proxy exited; see private/download_proxy.log')
                    try:
                        with campaign.httpx.Client(proxy='http://127.0.0.1:18844',trust_env=False,timeout=2) as client:
                            response=client.head('http://skillsbench-runtime.local/runtime.tar.gz');response.raise_for_status()
                        break
                    except campaign.httpx.HTTPError:time.sleep(1)
                else:raise RuntimeError('DLC asset proxy did not become ready')
            for index,job in enumerate(pack['jobs']):
                folder=original/'jobs'/job['id']
                if campaign.job_finished(folder,job):
                    if job['benchmark']=='skillsbench':previous=folder
                    continue
                if time.monotonic()>=deadline:break
                command=[sys.executable,str(Path(__file__).resolve()),'--pack',str(args.pack),'--run-dir',str(run_dir),
                    '--model-base',args.model_base,'--gateway-port',str(args.gateway_port),'--one-job',job['id'],
                    '--previous-skills',str(previous)]
                print(f"Starting {job['id']} ({index+1}/{len(pack['jobs'])})",flush=True)
                with (private/(job['id']+'.log')).open('a') as log:
                    worker=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    while worker.poll() is None:
                        campaign.write(run_dir/'progress.json',dict(at=campaign.now(),phase='running',pack=pack['pack_id'],
                            job=job['id'],worker_pid=worker.pid,model_base=args.model_base,seed=pack['seed'],failed_jobs=failed))
                        time.sleep(10)
                if worker.returncode or not campaign.job_finished(folder,job):failed.append(job['id'])
                if job['benchmark']=='skillsbench':previous=folder
                print(f"Completed dispatch: {job['id']}; exit={worker.returncode}",flush=True)
        finally:
            if worker and worker.poll() is None:worker.terminate();worker.wait()
            if any(j['benchmark']=='skillsbench' for j in pack['jobs']):
                with (private/'cleanup.log').open('a') as log:
                    subprocess.run([sys.executable,str(Path(__file__).resolve()),'--pack',str(args.pack),
                        '--run-dir',str(run_dir),'--cleanup-workers'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if proxy and proxy.poll() is None:proxy.terminate();proxy.wait(timeout=30)
            stopped.set()
        pending=[j['id'] for j in pack['jobs'] if not campaign.job_finished(original/'jobs'/j['id'],j)]
        phase='finished' if not pending else 'needs_attention' if failed else 'budget_reached'
        campaign.write(run_dir/'progress.json',dict(at=campaign.now(),phase=phase,pack=pack['pack_id'],pending=pending,failed_jobs=failed))
        print(json.dumps(dict(phase=phase,pending=pending,results=str(original/'jobs')),ensure_ascii=False),flush=True)
        if failed:raise SystemExit(1)


def check_environment(pack):
    import importlib.util
    needed=['httpx','dotenv','yaml','agentbay']
    if pack['benchmark']!='terminalbench':needed+=['clawarena_team','sglang','transformers','fastapi','uvicorn']
    missing=[name for name in needed if importlib.util.find_spec(name) is None]
    if missing:raise RuntimeError('Evaluation Python lacks: '+', '.join(missing)+'. Set EVAL_PYTHON to the prepared evaluation environment.')
    if pack['benchmark']=='terminalbench':
        subprocess.run([str(terminal.TB_PYTHON),'-c','from harbor.models.trial.config import TrialConfig; import agentbay'],check=True)
    print('Evaluation environment ready:',sys.executable,flush=True)


def main():
    os.umask(0o077)
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(key,None)
    parser=argparse.ArgumentParser();parser.add_argument('--pack',type=Path,required=True);parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--model-base',default='http://127.0.0.1:18600');parser.add_argument('--model-pid',type=int)
    parser.add_argument('--gateway-port',type=int,default=18753);parser.add_argument('--admission-hours',type=float,default=22)
    parser.add_argument('--one-job');parser.add_argument('--previous-skills',default='/tmp/no_previous_dlc_skills353')
    parser.add_argument('--dry-run',action='store_true');parser.add_argument('--check-env',action='store_true');parser.add_argument('--cleanup-workers',action='store_true');args=parser.parse_args()
    pack=json.loads(args.pack.read_text());run_dir=args.run_dir or args.pack.parent.parent/'runs'/pack['pack_id']
    if args.dry_run:
        print(json.dumps(dict(pack=pack['pack_id'],seed=pack['seed'],estimated_hours=pack['estimated_hours'],model_base=args.model_base,
            jobs=[dict(id=j['id'],remaining=len(j['tasks'])-completed_units(Path(pack['campaign_root']),j)) for j in pack['jobs']]),ensure_ascii=False,indent=2));return
    if args.check_env:check_environment(pack);return
    def interrupted(*_):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,interrupted)
    if args.cleanup_workers:cleanup_skills(pack,run_dir)
    elif args.one_job:run_one(pack,args,run_dir)
    else:run_pack(pack,args,run_dir)


if __name__=='__main__':main()
