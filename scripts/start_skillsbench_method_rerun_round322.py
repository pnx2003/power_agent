"""Fresh corrected-method cohort, preserved valid Base, then queued ClawArena."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import copy
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import httpx

ROOT = Path('/cpfs01/pnx/power_agent')
OLD = ROOT / 'artifacts/skillsbench_official_round312_20261019'
D = ROOT / 'artifacts/skillsbench_method_rerun_round322_20261020'
CLAW = ROOT / 'artifacts/clawarena_team_paired_round314_20261019'
PYTHON = ROOT / 'artifacts/clawarena_team_env_round305/bin/python'
PORT = 18814
sys.path.insert(0, str(ROOT))


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def state(phase, **fields):
    write(D/'orchestration.json', dict(fields, at=now(), pid=os.getpid(), phase=phase))
    print(phase, json.dumps(fields, ensure_ascii=False), flush=True)


def stop(pid, expected):
    path = Path(f'/proc/{pid}/cmdline')
    if path.exists() and expected.encode() in path.read_bytes():
        os.kill(pid, signal.SIGTERM)
        os.kill(pid, signal.SIGCONT)
        for _ in range(50):
            stat = Path(f'/proc/{pid}/stat')
            if not stat.exists() or stat.read_text().split()[2] == 'Z':
                return
            time.sleep(.1)
        raise RuntimeError(f'Process {pid} did not exit')


def link(source, target):
    if not target.exists():
        target.symlink_to(source)


def main():
    D.mkdir(exist_ok=True)
    if (D/'launch.json').exists():
        raise RuntimeError('This rerun is already launched; preserve its results')
    assert json.loads((ROOT/'artifacts/skillsbench_harness_probe_round322/result.json').read_text())['passed']
    state('freezing_previous_batch')
    queue = json.loads((CLAW/'queue.json').read_text())
    assert queue['phase'].startswith('waiting'), 'ClawArena has already started'
    stop(queue['queue_pid'], 'resume_clawarena_after_skills_retry_round317.py')
    follow = json.loads((OLD/'repair_followthrough_round320.json').read_text())
    stop(follow['pid'], 'finish_skillsbench_repairs_round320.py')
    previous_state = json.loads((OLD/'retry_controller_round315.json').read_text())
    stop(previous_state['pid'], 'run_skillsbench_retry_round315.py')
    old_manifest = json.loads((OLD/'manifest.json').read_text())
    write(D/'previous_manifest.json', old_manifest)
    write(OLD/'superseded_by_round322.json', dict(at=now(), destination=str(D),
        policy='Preserve old results; rerun all method tasks, retain valid Base and finish missing Base'))
    write(CLAW/'queue.json', dict(at=now(), phase='waiting_for_skillsbench_method_rerun',
        predecessor=str(D), previous_predecessor=str(OLD), queue_pid=os.getpid()))

    for name in ['runtime','runtime.tar.gz','tasks.tar.gz','tasks_repair_round320.tar.gz',
                 'official_agent_runtime_round320.tar.gz','download_cache_round320',
                 'environment_overrides_round320']:
        if (OLD/name).exists():
            link(OLD/name, D/name)
    for source in OLD.glob('backend_readiness*.json'):
        link(source, D/source.name)
    (D/'private').mkdir(exist_ok=True)
    secret = 'network_proxy_round315.json'
    shutil.copyfile(OLD/'private'/secret, D/'private'/secret)
    (D/'private'/secret).chmod(0o600)
    (D/'source').mkdir(exist_ok=True)
    sources = dict(scripts=['clawarena_paired_proxy_round307.py','skillsbench_official_gateway_round310.py',
        'run_skillsbench_corrected_round312.py','run_skillsbench_official_round310.py',
        'run_skillsbench_retry_round315.py','repair_skillsbench_failures_round320.py',
        'finish_skillsbench_repairs_round320.py','resume_clawarena_after_skills_retry_round317.py',
        'start_skillsbench_method_rerun_round322.py','skillsbench_runtime_proxy_round322.py'],
        power_agent=['skillsbench_feedback_signal_round310.py','responses_compat_round310.py'])
    for directory, names in sources.items():
        for name in names:
            shutil.copyfile(ROOT/directory/name, D/'source'/name)

    manifest = copy.deepcopy(old_manifest)
    manifest['run'] = str(D)
    manifest['adapter'] = 'round322: logical reply usage, Claude colon-free exit codes, restored reasoning history'
    manifest['concurrency_per_arm'] = 12
    method_keys = ['task','arm','task_path','cpus','memory_mb','agent_timeout_sec','verifier_timeout_sec']
    rows = []
    preserved = []
    for row in old_manifest['rows']:
        if row['arm'] == 'base':
            new = copy.deepcopy(row)
            if row.get('valid'):
                preserved.append(copy.deepcopy(row))
            elif row['phase'] != 'resource_blocked':
                if row['phase'] != 'running':
                    new.update(phase='queued', valid=False, reward=None)
                new['attempt_limit'] = len(row.get('attempts', []))+2
                slot = len(row.get('attempts', []))+1
                source = OLD/'trials/base'/row['task']/f'attempt{slot}'/'launch.json'
                if source.exists():
                    target = D/'trials/base'/row['task']/f'attempt{slot}'/'launch.json'
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
        else:
            new = {key:copy.deepcopy(row[key]) for key in method_keys}
            new.update(phase='resource_blocked' if row['phase']=='resource_blocked' else 'queued',
                       valid=False, reward=None, attempts=[], attempt_limit=2)
            if row['phase']=='resource_blocked':
                new['reason'] = row.get('reason')
        rows.append(new)
    manifest['rows'] = rows
    write(D/'manifest.json', manifest)
    write(D/'preserved_base.json', preserved)
    write(D/'manifest_before_retry_round315.json', manifest)
    scope = dict(at=now(), source_run=str(OLD), planned_method=87,
        method_fresh_queued=sum(r['arm']=='thought05' and r['phase']=='queued' for r in rows),
        method_resource_blocked=sum(r['arm']=='thought05' and r['phase']=='resource_blocked' for r in rows),
        base_valid_preserved=len(preserved), base_missing=sum(r['arm']=='base' and not r.get('valid') and r['phase']!='resource_blocked' for r in rows),
        fixed_adapter_probe=str(ROOT/'artifacts/skillsbench_harness_probe_round322/result.json'),
        official_tasks_skills_verifiers_resources_timeouts_unchanged=True,
        method_old_rewards_reused=False, valid_zero_rewards_preserved=True,
        retries='Only infrastructure failures; keep first valid result, including zero',
        per_backend_concurrency=8, clawarena_queue_after_this_run=True)
    write(D/'scope.json', scope)
    for name in ['physical_calls.jsonl','sampling_stages.jsonl','assistant_history_replies.jsonl']:
        if (OLD/name).exists():
            with (D/name).open('w') as target:
                for line in (OLD/name).open():
                    if line.endswith('\n') and json.loads(line).get('arm')=='base':
                        target.write(line)
    snapshot = json.loads((OLD/'assistant_history_snapshot.json').read_text())
    write(D/'assistant_history_snapshot.json', [r for r in snapshot if r['arm']=='base'])

    # Stop legacy relay consumers before new workers adopt the same VM queues.
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv = path.read_bytes()
            if b'skillsbench_relay_worker_round310.py\0' in argv and str(OLD/'private').encode() in argv:
                stop(int(path.parent.name), 'skillsbench_relay_worker_round310.py')
        except (FileNotFoundError, ProcessLookupError):
            pass
    with httpx.Client(trust_env=False, timeout=3) as client:
        for _ in range(60):
            active = False
            for port in (18810, 18812):
                try:
                    active |= any(client.get(f'http://127.0.0.1:{port}/health').json()['active'].values())
                except httpx.ConnectError:
                    pass
            if not active:
                break
            time.sleep(1)
        else:
            raise RuntimeError('Old model requests did not drain')
    for pid in (2036492, 2036868):
        stop(pid, 'skillsbench_official_gateway_round310.py')

    state('checking_reusable_vms', **scope)
    os.environ['SKILLSBENCH_RUN_DIR'] = str(D)
    from scripts import run_skillsbench_official_round310 as base
    active_base = {r.get('worker') for r in rows if r['arm']=='base' and r['phase']=='running'}
    candidates = {f'thought05-{i}':previous_state['workers'].get(f'thought05-{i}',{}) for i in range(12)}
    candidates.update({f'base-{i}':previous_state['workers'].get(f'base-{i}',{}) for i in range(5)})
    inspection = []

    def inspect(pair):
        worker, previous = pair
        sid = previous.get('session_id')
        if not sid:
            return worker, {}, dict(worker=worker, reusable=False, reason='No previous VM')
        client = base.AgentBay()
        try:
            session = client.get(sid).session
            if session is None:
                raise RuntimeError('Previous VM no longer exists')
            if worker.startswith('thought05-'):
                launches = []
                for source in (OLD/'trials/thought05').glob('*/attempt*/launch.json'):
                    launch = json.loads(source.read_text())
                    if launch['session_id']==sid:
                        launches.append(launch['remote_pid'])
                cleanup = """import os,signal
for pid in %s:
 try:
  text=open('/proc/'+str(pid)+'/cmdline','rb').read()
  if b'/tmp/skillsbench-official/jobs/' in text and b'thought05-' in text:os.killpg(int(pid),signal.SIGTERM)
 except (FileNotFoundError,ProcessLookupError):pass
""" % repr([int(pid) for pid in launches])
                import shlex
                base.command(session, 'sudo python3 -c '+shlex.quote(cleanup), timeout=15)
                base.command(session, 'sudo docker ps -aq | xargs -r sudo docker rm -f >/dev/null', timeout=30)
            info = json.loads(base.command(session, "python3 -c 'import json,shutil; d=shutil.disk_usage(\"/\"); print(json.dumps(dict(free_gb=round(d.free/2**30,2))))'", timeout=15))
            if info['free_gb'] < 3 and worker not in active_base:
                client.delete(session)
                return worker, {}, dict(worker=worker, reusable=False, reason='Full disk; replace VM', **info)
            source = OLD/'private'/f'{worker}.json'
            config = json.loads(source.read_text())
            if config['session_id'] != sid:
                raise RuntimeError('Cached relay belongs to another VM')
            config['model_gateway'] = f'http://127.0.0.1:{PORT}'
            target = D/'private'/source.name
            write(target, config)
            target.chmod(0o600)
            return worker, dict(session_id=sid), dict(worker=worker, reusable=True, **info)
        except Exception as exc:
            return worker, {}, dict(worker=worker, reusable=False, reason=str(exc)[:300])

    with ThreadPoolExecutor(max_workers=4) as pool:
        checked = list(pool.map(inspect, candidates.items()))
    workers = {}
    for worker, previous, record in checked:
        workers[worker] = previous
        inspection.append(record)
    write(D/'vm_reuse_inspection.json', inspection)
    write(D/'retry_controller_round315.json', dict(at=now(), phase='preparing', workers=workers))
    env = dict(os.environ, SKILLSBENCH_RUN_DIR=str(D), SKILLSBENCH_REUSE_RUN_DIR=str(OLD),
        SKILLSBENCH_GATEWAY_PORT=str(PORT), SKILLSBENCH_GATEWAY_PORTS=str(PORT),
        SKILLSBENCH_CONCURRENCY_PER_ARM='24', SKILLSBENCH_CONCURRENCY_PER_BACKEND='8',
        SKILLSBENCH_VM_WORKERS_PER_ARM='12', SKILLSBENCH_VM_PREPARATIONS='4',
        SKILLSBENCH_RETRY_TAG='round322', SKILLSBENCH_DOWNLOAD_PROXY_PORT='18844',
        SKILLSBENCH_RUNTIME_ASSET_PROXY='1',
        SKILLSBENCH_RELIABLE_DOWNLOADS='1', SKILLSBENCH_KEEP_RETRY_VMS='1',
        SKILLSBENCH_TASK_ARCHIVE=str(D/'tasks_repair_round320.tar.gz'),
        SKILLSBENCH_AGENT_RUNTIME_CACHE=str(D/'official_agent_runtime_round320.tar.gz'),
        SKILLSBENCH_NEW_WORKER_GATEWAY=f'http://127.0.0.1:{PORT}',
        SKILLSBENCH_READINESS_FILES=','.join(str(p) for p in D.glob('backend_readiness*.json')))
    env.pop('SKILLSBENCH_BACKEND_ALLOWLIST', None)
    env.pop('SKILLSBENCH_FALLBACK_GATEWAY', None)
    for key in ('http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY'):
        env.pop(key, None)

    def spawn(script, logfile, python=PYTHON):
        with (D/logfile).open('a') as log:
            return subprocess.Popen([str(python), '-u', str(ROOT/'scripts'/script)],
                cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)

    with httpx.Client(proxy='http://127.0.0.1:18844', trust_env=False, timeout=3) as client:
        try:
            client.head('http://skillsbench-runtime.local/verifier-tools.tar.gz').raise_for_status()
        except httpx.ConnectError:
            spawn('skillsbench_runtime_proxy_round322.py', 'runtime_proxy.log')
    gateway = spawn('skillsbench_official_gateway_round310.py', 'gateway.log')
    with httpx.Client(trust_env=False, timeout=3) as client:
        for _ in range(60):
            if gateway.poll() is not None:
                raise RuntimeError('Corrected gateway exited')
            try:
                health = client.get(f'http://127.0.0.1:{PORT}/health').json()
                if health['cap_per_backend']==8:
                    break
            except httpx.ConnectError:
                pass
            time.sleep(.5)
        else:
            raise RuntimeError('Corrected gateway did not start')
    controller = spawn('run_skillsbench_retry_round315.py', 'controller.log', base.PYTHON)
    # Hold the downstream queue across all infrastructure retry waves.
    write(D/'repair_followthrough_active_round320.json', dict(started_at=time.time(), phase='starting'))
    follow = spawn('finish_skillsbench_repairs_round320.py', 'followthrough.log')
    claw = spawn('resume_clawarena_after_skills_retry_round317.py', 'clawarena_queue.log')
    launch = dict(at=now(), gateway_pid=gateway.pid, gateway_port=PORT,
        controller_pid=controller.pid, followthrough_pid=follow.pid, clawarena_queue_pid=claw.pid,
        backends=health['backends'], scope=scope)
    write(D/'launch.json', launch)
    write(ROOT/'artifacts/skillsbench_current_run.json', dict(launch, directory=str(D)))
    state('running', **launch)


if __name__ == '__main__':
    main()
