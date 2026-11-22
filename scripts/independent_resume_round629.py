"""Resume round628 with one autonomous queue and local services per machine."""
import argparse
import collections
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

R = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(R))
from scripts.analyze_evidence_round593 import read, score_rows

OLD = R/'artifacts/paper_confirmation_round628_20261121'
D = R/'artifacts/independent_resume_round629_20261122'
PY = R/'artifacts/clawarena_team_env_round305/bin/python'
NODES = ['153', '155', '140', '154', '147', 'local']


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f'.{os.getpid()}.tmp629')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def environment(node):
    env = {k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    env.update(PYTHONPATH=str(R)+':/cpfs01/pnx/terminal-bench-2-1',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        TOKENIZERS_PARALLELISM='false', RESEARCH_BACKGROUND_JOB='1',
        LITELLM_LOCAL_MODEL_COST_MAP='True', PYTHONUNBUFFERED='1',
        POWER_ACTOR_CAP_CONFIG=str(D/'nodes'/node/'actor_caps.json'),
        POWER_NATIVE_ADMISSION_LOG=str(D/'nodes'/node/'native_admission.jsonl'))
    return env


def alive(state):
    if state.get('host') != socket.gethostname():
        return False
    pid = state.get('supervisor_pid')
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0] != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


def healthy(url):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=3) as response:
            return response.status == 200
    except OSError:
        return False


def prepare():
    if (D/'registration.json').exists():
        return
    D.mkdir(parents=True, exist_ok=True)
    registration = read(OLD/'registration.json')
    status = read(OLD/'status.json')
    remaining_seconds = 12*3600 - (status['at']-status['start_epoch'])
    assigned = {n:[] for n in NODES}
    loads = {n:collections.Counter() for n in NODES}
    initial = {}
    for job in registration['jobs']:
        spec = read(Path(job['folder'])/'job.json')
        scores = score_rows(spec)
        initial[job['id']] = scores
        missing = job['planned']-len(scores)
        if missing <= 0:
            continue
        node = min(NODES, key=lambda n:(loads[n][job['priority']],sum(loads[n].values()),NODES.index(n)))
        assigned[node].append(dict(job, initial_completed=len(scores)))
        loads[node][job['priority']] += missing
        write(D/'original_specs'/f"{job['id']}.json",spec)
    for node in NODES:
        endpoint = 'http://127.0.0.1:'+('18610' if node == 'local' else '18600')
        folder = D/'nodes'/node
        write(folder/'queue.json',dict(node=node,endpoint=endpoint,jobs=assigned[node],
            remaining_seconds=remaining_seconds,task_slots=8))
        write(folder/'actor_caps.json',dict(endpoint_caps={endpoint.removeprefix('http://'):12}))
    write(D/'initial_outcomes.json',initial)
    write(D/'registration.json',dict(at=time.time(),source=str(OLD/'registration.json'),
        nodes=NODES,remaining_seconds=remaining_seconds,total_tasks=registration['total_tasks'],
        initial_completed=sum(map(len,initial.values())),
        node_jobs={n:len(v) for n,v in assigned.items()},node_remaining={n:dict(loads[n]) for n in NODES},
        ownership='Fixed, disjoint job lists; one detached manager per physical machine; no central coordinator or local-machine service dependency.',
        recovery='Retain first valid outcomes, including zero; only unfinished tasks resume. Seeds, policies, prompts, model weights/dtype, tools and task budgets remain frozen.',
        stopping='Each node runs for the unused portion of the original twelve-hour campaign, measured from its own restart. Stop only its experiment workers; keep model services available.'))


def launch(node, state_path, command, log_path, extra=None):
    env = environment(node)
    env.update(extra or {})
    with log_path.open('ab') as log:
        proc = subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),
            '--state',str(state_path),'--',*map(str,command)],cwd=R,env=env,
            stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    return proc


def ensure_services(node):
    folder = D/'nodes'/node
    services = [
        ('audio','http://127.0.0.1:18912/health',
         [R/'artifacts/gemma_audio_round421_20261030/env/bin/python',R/'scripts/serve_gemma_audio_round552.py'],
         dict(CUDA_VISIBLE_DEVICES='7',GEMMA_MEMORY_FRACTION='.23',GEMMA_RUN_DIR=str(folder/'gemma'))),
        ('assets',None,[PY,R/'scripts/skills_runtime_proxy_round408.py','--port','18844'],{}),
        ('assets_retry',None,[PY,R/'scripts/skills_runtime_proxy_round408.py','--port','18849'],{}),
    ]
    for name,health,command,extra in services:
        state = folder/(name+'_supervisor.json')
        if alive(read(state)) or (health and healthy(health)):
            continue
        port = 18844 if name == 'assets' else 18849 if name == 'assets_retry' else None
        if port:
            with socket.socket() as stream:
                if stream.connect_ex(('127.0.0.1',port)) == 0:
                    continue
        launch(node,state,command,folder/(name+'.log'),extra)


def reopen(job, endpoint):
    folder = Path(job['folder'])
    spec = read(folder/'job.json')
    spec.update(endpoint=endpoint,endpoints=[endpoint],endpoint_caps538={endpoint:12},
        omni_api_base552='http://127.0.0.1:18912/v1',embedding_url='http://127.0.0.1:19851/v1')
    if spec['benchmark'] == 'skillsbench':
        manifest = read(folder/'manifest.json')
        if manifest:
            for row in manifest['rows']:
                if not row.get('valid'):
                    row.update(phase='queued',error=None,attempt_limit=len(row.get('attempts',[]))+2)
            write(folder/'manifest.json',manifest)
    if spec['benchmark'] == 'terminalbench':
        attempts = collections.Counter(r['task'] for r in read(folder/'terminal_manifest.json').get('rows',[]))
        spec['attempt_limit'] = max([spec.get('attempt_limit',2)]+[n+2 for n in attempts.values()])
    write(folder/'job.json',spec)


def run(node):
    folder = D/'nodes'/node
    lock = (folder/'manager.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    queue = read(folder/'queue.json')
    jobs = queue['jobs']
    endpoint = queue['endpoint']
    window = read(folder/'window.json')
    if not window:
        window = dict(start_epoch=time.time(),deadline_epoch=time.time()+queue['remaining_seconds'])
        write(folder/'window.json',window)
    history = read(folder/'history.json')
    active = {}
    children = {}
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    for job in jobs:
        state = read(Path(job['folder'])/'supervisor.json')
        if alive(state) and state.get('exit_code') is None:
            active[job['id']] = dict(job,supervisor_pid=state['supervisor_pid'])
    while time.time()<window['deadline_epoch'] and not stopping:
        ensure_services(node)
        task_slots = int(read(folder/'tuning.json').get('task_slots',queue['task_slots']))
        counts = {j['id']:len(score_rows(read(Path(j['folder'])/'job.json'))) for j in jobs}
        for name,job in list(active.items()):
            proc = children.get(name)
            state = read(Path(job['folder'])/'supervisor.json')
            running = proc.poll() is None if proc is not None else alive(state) and state.get('exit_code') is None
            if not running:
                if proc is not None:
                    proc.wait()
                history.setdefault(name,{}).update(last_exit_at=time.time(),exit_code=proc.returncode if proc is not None else state.get('exit_code'))
                del active[name]
        occupied = sum(j['workers'] for j in active.values())
        model_ready = healthy(endpoint+'/health')
        audio_ready = healthy('http://127.0.0.1:18912/health')
        for job in jobs:
            name = job['id']
            entry = history.get(name,{})
            if name in active or counts[name]>=job['planned'] or entry.get('launches',0)>=3:
                continue
            if not model_ready or occupied+job['workers']>task_slots or (job['domain']=='claw' and not audio_ready):
                continue
            if time.time()-entry.get('last_exit_at',0)<60:
                continue
            reopen(job,endpoint)
            jf = Path(job['folder'])
            proc = launch(node,jf/'supervisor.json',
                [PY,R/'scripts/run_priority_job_round593.py','--job',jf/'job.json'],jf/'dispatch.log')
            children[name] = proc
            active[name] = dict(job,supervisor_pid=proc.pid)
            history[name] = dict(entry,launches=entry.get('launches',0)+1,last_launch=time.time(),supervisor_pid=proc.pid)
            occupied += job['workers']
            write(folder/'history.json',history)
        pending = [j['id'] for j in jobs if counts[j['id']]<j['planned'] and j['id'] not in active]
        write(folder/'status.json',dict(at=time.time(),node=node,host=socket.gethostname(),manager_pid=os.getpid(),
            **window,endpoint=endpoint,model_ready=model_ready,audio_ready=audio_ready,
            occupied_slots=occupied,target_task_slots=task_slots,active=active,completed_tasks=sum(counts.values()),
            planned_tasks=sum(j['planned'] for j in jobs),pending_jobs=len(pending),
            jobs=[dict(id=j['id'],completed=counts[j['id']],planned=j['planned'],
                phase='complete' if counts[j['id']]>=j['planned'] else 'running' if j['id'] in active else 'needs_attention' if history.get(j['id'],{}).get('launches',0)>=3 else 'queued') for j in jobs]))
        write(folder/'history.json',history)
        if not active and not pending:
            break
        if not active and pending and all(history.get(n,{}).get('launches',0)>=3 for n in pending):
            break
        time.sleep(20)
    for job in active.values():
        state = read(Path(job['folder'])/'supervisor.json')
        if alive(state):
            os.kill(state['supervisor_pid'],signal.SIGTERM)
    write(folder/'finished.json',dict(at=time.time(),reason='requested_stop' if stopping else 'deadline' if time.time()>=window['deadline_epoch'] else 'queue_finished',
        incomplete_jobs=[j['id'] for j in jobs if len(score_rows(read(Path(j['folder'])/'job.json')))<j['planned']]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--node',choices=NODES)
    args = parser.parse_args()
    prepare() if args.prepare else run(args.node)
