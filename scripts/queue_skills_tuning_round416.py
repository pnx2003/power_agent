"""Twenty-hour, paired SkillsBench tuning queues; persistent serving is reusable.

Controllers run locally for local/147/168, while inference stays on the named
physical host. Node189 has its own manually launched controller and registry.
Only infrastructure-invalid outcomes are resumed; valid zeros are final.
"""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from power_agent.skills_tuning_round416 import CANDIDATES, MAIN, install
from scripts.shared_endpoint_actor_reservations import process_live
from power_agent.experiment_priority_round428 import seed_admitted

RUN = ROOT / 'artifacts/skills_tuning_round416_20261029'
REFERENCE = ROOT / 'artifacts/skills_resume_round389_20261027/local'
PYTHON = ROOT / 'artifacts/clawarena_team_env_round305/bin/python'
DRIVER = ROOT / 'scripts/run_skills_tuning_round416.py'
ENDPOINTS = {'local': 'http://127.0.0.1:18600',
             '147': 'http://109.22.128.147:18600',
             '168': 'http://109.22.128.168:18600',
             '189': 'http://127.0.0.1:18600'}
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp-' + str(os.getpid()))
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (RUN / 'registration.json').exists():
            return read(RUN / 'registration.json')
        from power_agent import progress_sampling_round355 as sampling
        profiles = install(sampling)
        original = read(REFERENCE / 'plan.json')
        all_tasks = list(original['tasks']['skillsbench'])
        pilot = read(ROOT / 'artifacts/skills_anchor_round414_20261029/registration.json')
        development = list(pilot['tasks'])
        remaining = sorted(set(all_tasks) - set(development))
        random.Random(416).shuffle(remaining)
        development += remaining[:24 - len(development)]
        confirmation = [t for t in all_tasks if t not in development]
        random.Random(417).shuffle(development)
        random.Random(418).shuffle(confirmation)
        templates = {r['task']: r for r in read(REFERENCE / 'skills_template.json')}
        # One independent immutable source tree per physical host. Existing
        # campaigns and their running imports are never edited.
        roles = {}
        for index, role in enumerate(ENDPOINTS):
            directory = RUN / role
            source = directory / 'source'
            for name in ['gateway_source', 'terminal_source']:
                shutil.copytree(REFERENCE / name, source / name,
                    ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
                cap = source / name / 'scripts/shared_endpoint_actor_reservations.py'
                text = cap.read_text()
                start = text.index('CAP_CONFIG=')
                end = text.index('\n', start)
                text = text[:start] + f'CAP_CONFIG=Path({str(directory / "endpoint_capacity.json")!r})' + text[end:]
                cap.write_text(text)
            write(directory / 'endpoint_capacity.json', {'endpoint_caps': {
                endpoint.removeprefix('http://'): 12 for endpoint in ENDPOINTS.values()}})
            blocks = [
                ('01_development', development, 333, [MAIN, CANDIDATES[role]], 4.4),
                ('02_confirmation', confirmation, 333, [MAIN, CANDIDATES[role]], 10.5),
                ('03_seed_replication', development[:12], 444, [MAIN, CANDIDATES[role]], 2.2),
                ('04_window_diagnostic', development[:12], 333,
                    [CANDIDATES[role], f'skills_secondary_{role}416'], 2.2),
            ]
            registered = []
            for bi, (name, tasks, seed, policies, hours) in enumerate(blocks):
                campaign = directory / name
                campaign.mkdir(parents=True, exist_ok=True)
                for item in ['gateway_source', 'terminal_source']:
                    (campaign / item).symlink_to(source / item)
                for item in ['assets', 'inventory.json', 'environment_overrides_round390']:
                    if (REFERENCE / item).exists():
                        (campaign / item).symlink_to(REFERENCE / item)
                plan = dict(original, tasks=dict(original['tasks'], skillsbench=tasks),
                    method=MAIN, controls=policies[1:], default_seed=seed,
                    automatic_replication=False, method_source='frozen ablate_error_types')
                write(campaign / 'plan.json', plan)
                write(campaign / 'skills_template.json', [templates[t] for t in tasks])
                registered.append(dict(name=name, tasks=tasks, seed=seed, policies=policies,
                    priority=bi + 1, estimated_hours=hours,
                    gateway_ports=[21600 + index * 40 + bi * 4 + a for a in range(2)]))
            roles[role] = dict(endpoint=ENDPOINTS[role], blocks=registered,
                execution='manual launch on node189' if role == '189' else 'local coordinator, named-host inference')
        registration = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            model=original['model'], main_source_policy='ablate_error_types', profiles=profiles,
            hours_per_parallel_lane=20, total_parallel_wall_window_hours=20,
            estimated_work_hours_per_lane=19.3, concurrency_per_arm=6,
            physical_request_cap=12, development_tasks=development,
            confirmation_tasks=confirmation,
            task_selection='Prior 12-task anchor pilot retained in development; add12 by fixed seed416, no reward selection. Remaining57 disjoint tasks are confirmation for this tuning campaign, not globally unseen benchmark tasks.',
            seed_design='333 core;444 independent replication; same task order in both arms',
            comparisons='Each candidate compared with its same-host, same-seed main control; never pick best control from another host. Do not replace the registered main with a candidate.',
            outcomes='First valid official reward including zero; infrastructure failures can resume. No verifier feedback in sampling. No prompt/tool/budget changes.',
            serving='Reuse healthy Qwen endpoint even if its serving process survives old experiments. Never wait for GPU memory to become zero; never terminate an unrelated service.',
            stopping='Do not start a new block unless its estimated complete paired work fits remaining20h. Running official tasks drain normally after the launch window; infrastructure retries bounded per block.',
            roles=roles)
        write(RUN / 'registration.json', registration)
        return registration


def model_state(endpoint):
    try:
        with OPENER.open(endpoint + '/model_info', timeout=4) as response:
            info = json.load(response)
        with OPENER.open(endpoint + '/get_load', timeout=4) as response:
            loads = json.load(response)
        return dict(ready=Path(info.get('model_path', '')).name == 'Qwen3.5-35B-A3B',
            model_path=info.get('model_path'),
            requests=sum((r.get('num_reqs', 0) or 0) + (r.get('num_waiting_reqs', 0) or 0) for r in (loads or [])))
    except (OSError, ValueError, TypeError) as error:
        return dict(ready=False, error=type(error).__name__)


def result(role, block, policy):
    folder = RUN / role / block['name'] / 'jobs' / f'skillsbench_{policy}_s{block["seed"]}'
    rows = read(folder / 'manifest.json').get('rows', [])
    valid = [r for r in rows if r.get('valid')]
    return dict(policy=policy, valid=len(valid), planned=len(block['tasks']),
        mean=sum(r['reward'] for r in valid) / len(valid) if valid else None)



def node189_tail_overlap():
    """An explicit launcher opt-in permits at most one old environment tail."""
    flag=read(RUN/'189/allow_tail_overlap.json')
    if not flag.get('enabled'):return None
    base=ROOT/'artifacts/main_ablation_round404_20261027'
    plan=read(base/'allocation.json');remaining=0;pending_ids=set()
    for job in plan.get('jobs',[]):
        if job.get('role')!='node189' or job.get('priority')!='ablation':continue
        folder=base/'node189/campaign/jobs'/job['id']
        if job['benchmark']=='skillsbench':
            manifest=read(folder/'manifest.json')
            valid=sum(bool(r.get('valid')) for r in manifest.get('rows',[]))
        elif job['benchmark']=='terminalbench':valid=read(folder/'terminal_scores.json').get('valid',0)
        else:
            terminal=read(folder/'terminal.json')
            valid=terminal.get('completed_units',0) if terminal.get('phase')=='finished' else 0
        missing=max(0,job['tasks']-valid)
        remaining+=missing
        if missing:pending_ids.add(job['id'])
    if not plan.get('jobs') or remaining>int(flag.get('max_remaining_tasks',1)):return None
    state=read(base/'node189/status.json')
    # Only the identified old core actors are exempt; unrelated experiments
    # still block. The serving daemon is never counted as a predecessor.
    ignored={j['pid'] for j in state.get('active_jobs',[]) if j['id'] in pending_ids}
    return dict(remaining=remaining,ignored_pids=ignored)


def node189_predecessors():
    # A serving daemon is not an experiment. Only currently running actors
    # delay admission. Old supervisors that are just waiting do not block.
    actors = []
    overlap=node189_tail_overlap()
    ignored=overlap['ignored_pids'] if overlap else set()
    names = {'run_main_ablation_round404.py', 'run_skills_resume_round389.py',
             'run_qwen36_progress_round378.py', 'terminal_trial_entry_round335.py',
             'run_paper_baselines_round402.py'}
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv = [a.decode(errors='replace') for a in proc.read_bytes().split(b'\0') if a]
        except OSError:
            continue
        if any(Path(a).name in names for a in argv) and process_live(int(proc.parent.name)) and int(proc.parent.name) not in ignored:
            actors.append(int(proc.parent.name))
    state = read(ROOT / 'artifacts/main_ablation_round404_20261027/node189/status.json')
    if state.get('host') == socket.gethostname() and state.get('pending_ablations') and overlap is None:
        actors.append('queued-node189-ablations')
    return actors


def environment():
    env = dict(os.environ, TOKENIZERS_PARALLELISM='false', RAYON_NUM_THREADS='1', GOMAXPROCS='2', TOKIO_WORKER_THREADS='1',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        AGENTBAY_KEY_SOFT_CAP='64', AGENTBAY_KEY_IDS='9a2e2d,94825e,f16e72,600b0c,580916,798cc7', SKILLSBENCH_VM_PREPARATIONS='2',
        PAPER_BASELINES_ACTIVE_QUEUE='round402')
    for key in list(env):
        if key.lower() in ['http_proxy', 'https_proxy', 'all_proxy']:
            env.pop(key)
    return env



def extend_reserve(role, registration):
    """Add real independent-seed trials if a fast host exhausts its queue early."""
    directory=RUN/role
    extra=read(directory/'reserve_blocks.json').get('blocks',[])
    seed=1300+len(extra)
    first=registration['roles'][role]['blocks'][0]
    block=dict(first,name=f'auto_reserve_s{seed}',seed=seed,tasks=first['tasks'][:12],
        estimated_hours=2.2,only_before_minimum_hours=True,
        gateway_ports=[22400+list(ENDPOINTS).index(role)*500+len(extra)*2+a for a in range(2)])
    campaign=directory/block['name'];campaign.mkdir(parents=True,exist_ok=True)
    for name in ['gateway_source','terminal_source']:
        (campaign/name).symlink_to((directory/'source'/name).resolve())
    for name in ['assets','inventory.json','environment_overrides_round390']:
        if (REFERENCE/name).exists():(campaign/name).symlink_to((REFERENCE/name).resolve())
    plan=read(directory/first['name']/'plan.json')
    plan.update(tasks=dict(plan['tasks'],skillsbench=block['tasks']),default_seed=seed)
    write(campaign/'plan.json',plan)
    write(campaign/'skills_template.json',[r for r in read(REFERENCE/'skills_template.json') if r['task'] in block['tasks']])
    extra.append(block);write(directory/'reserve_blocks.json',dict(blocks=extra))
    registration['roles'][role]['blocks'].append(block)
    return block



def post_exploration_ready(role, once=False):
    """Essential follow-ups precede optional seed filling, including after15h."""
    from scripts import queue_post_exploration_round417 as followup
    if followup.finished(role):return True
    directory=followup.RUN/role;directory.mkdir(parents=True,exist_ok=True)
    if not once:
        with (directory/'queue.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:return False
        with (directory/'queue.log').open('a') as log:
            subprocess.Popen([str(PYTHON),'-u',str(ROOT/'scripts/queue_post_exploration_round417.py'),
                '--role',role],cwd=ROOT,env=environment(),stdin=subprocess.DEVNULL,
                stdout=log,stderr=log,start_new_session=True)
    return False



def runnable_blocks(role, registration, block_rows, pending):
    """Remote development and confirmation have fixed recipes and disjoint tasks.

    They can overlap without selecting methods from rewards. Later diagnostics
    and independent seeds retain their existing admission order.
    """
    if (role in ['local','147','168'] or role=='189' and read(RUN/'189/allow_tail_overlap.json').get('enabled')) and pending['name'] in ['01_development','02_confirmation']:
        return [block for block,row in zip(registration['roles'][role]['blocks'][:2],block_rows[:2]) if not row['complete']]
    return [pending]


def run(role, endpoint=None, once=False):
    registration = prepare()
    if role == '189':
        expected = read(ROOT / 'artifacts/main_ablation_round404_20261027/node189/status.json').get('host')
        if expected and socket.gethostname() != expected:
            raise RuntimeError('Run the node189 launcher on node189 itself.')
    directory = RUN / role
    endpoint = endpoint or ENDPOINTS[role]
    registration['roles'][role]['blocks'].extend(read(directory/'reserve_blocks.json').get('blocks',[]))
    with (directory / 'queue.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Queue already running:', role, flush=True)
            return
        state = read(directory / 'state.json')
        started = state.get('started')
        approved = set(state.get('approved_blocks', []))
        active = {}
        attempts = state.get('attempts', {})
        last_exit = {}
        # Adopt detached workers after a coordinator restart on this host.
        for proc in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                argv = [a.decode() for a in proc.read_bytes().split(b'\0') if a]
            except (OSError, UnicodeError):
                continue
            if str(DRIVER) not in argv or '--campaign' not in argv:
                continue
            campaign = Path(argv[argv.index('--campaign') + 1])
            if campaign.parent != directory or not process_live(int(proc.parent.name)):
                continue
            policy = argv[argv.index('--policy') + 1]
            active[(campaign.name, policy)] = int(proc.parent.name)
        while True:
            health = model_state(endpoint)
            for key, pid in list(active.items()):
                if not process_live(pid):
                    active.pop(key)
                    last_exit[key] = time.time()
            block_rows = []
            for block in registration['roles'][role]['blocks']:
                scores = [result(role, block, p) for p in block['policies']]
                block_rows.append(dict(name=block['name'], results=scores,
                    complete=all(s['valid'] == s['planned'] for s in scores)))
            core_complete=len(block_rows)>=2 and all(row['complete'] for row in block_rows[:2])
            followup_wait=core_complete and not post_exploration_ready(role,once)
            pending = next((b for b, row in zip(registration['roles'][role]['blocks'], block_rows)
                if not row['complete']), None)
            predecessors = node189_predecessors() if role == '189' and started is None else []
            elapsed = (time.time() - started) / 3600 if started else 0
            remaining = max(0, 20 - elapsed)
            if pending is None and elapsed < 15 and not once:
                pending=extend_reserve(role,registration)
            phase = 'running' if active else 'waiting_for_model'
            if predecessors:
                phase = 'waiting_for_existing_actors'
            elif followup_wait:
                phase = 'waiting_for_post_exploration_ablations'
            elif pending and pending['name'] not in ['01_development','02_confirmation'] and not seed_admitted():
                phase = 'waiting_for_full_main_base_ablations'
            elif pending is None:
                phase = 'finished'
            elif not active and pending['name'] not in ['01_development','02_confirmation'] and elapsed >= 15:
                phase = 'budget_complete'
            elif pending.get('only_before_minimum_hours') and elapsed >= 15 and not active:
                phase = 'budget_complete'
            elif remaining <= 0 and pending['name'] not in ['01_development','02_confirmation']:
                phase = 'draining' if active else 'budget_complete'
            elif health['ready']:
                if started is None and not once:
                    started = time.time()
                phase = 'running'
                if not once:
                    approved.add(pending['name'])
                    for work in runnable_blocks(role,registration,block_rows,pending):
                        for arm, policy in enumerate(work['policies']):
                            key = (work['name'], policy)
                            score = result(role, work, policy)
                            if score['valid'] == score['planned'] or key in active:
                                continue
                            tag = ':'.join(key)
                            if time.time() - last_exit.get(key, 0) < 180:
                                continue
                            if attempts.get(tag, 0) >= 3:
                                phase = 'needs_attention'
                                continue
                            command = [str(PYTHON), '-u', str(DRIVER),
                                '--campaign', str(directory / work['name']), '--policy', policy,
                                '--seed', str(work['seed']), '--endpoint', endpoint,
                                '--gateway-port', str(work['gateway_ports'][arm]), '--concurrency', '6']
                            logpath = directory / 'logs' / (tag.replace(':', '_') + '.log')
                            logpath.parent.mkdir(exist_ok=True)
                            with logpath.open('a') as log:
                                child = subprocess.Popen(command, cwd=ROOT, env=environment(),
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
                            active[key] = child.pid
                            attempts[tag] = attempts.get(tag, 0) + 1
                            print('START', role, tag, child.pid, flush=True)
            state = dict(at=time.time(), host=socket.gethostname(), pid=os.getpid(),
                started=started, approved_blocks=sorted(approved), attempts=attempts,
                active=[dict(block=k[0], policy=k[1], pid=v) for k, v in active.items()])
            write(directory / 'state.json', state)
            write(directory / 'status.json', dict(state, phase=phase, endpoint=endpoint,
                model=health, elapsed_hours=elapsed, remaining_hours=remaining,
                blocks=block_rows, predecessor_actor_pids=predecessors,
                post_exploration_required=True, post_exploration_waiting=followup_wait,
                persistent_serving_allowed=True, physical_request_cap=12))
            if once or phase in ['finished', 'budget_complete']:
                return
            time.sleep(30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', choices=list(ENDPOINTS))
    parser.add_argument('--endpoint')
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--launch-accessible', action='store_true')
    args = parser.parse_args()
    registration = prepare()
    if args.prepare:
        print(json.dumps(dict(registration=str(RUN / 'registration.json'),
            development=len(registration['development_tasks']),
            confirmation=len(registration['confirmation_tasks']), roles=list(ENDPOINTS))))
        return
    if args.launch_accessible:
        children = []
        for role in ['local', '147', '168']:
            with (RUN / role / 'queue.log').open('a') as log:
                child = subprocess.Popen([sys.executable, '-u', __file__, '--role', role],
                    cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL,
                    stdout=log, stderr=log, start_new_session=True)
            children.append(dict(role=role, pid=child.pid, endpoint=ENDPOINTS[role]))
        write(RUN / 'deployment.json', dict(at=time.time(), controllers=children,
            node189='prepared; manual launch required on inaccessible host'))
        print(json.dumps(children))
        return
    if not args.role:
        parser.error('--role or --launch-accessible is required')
    run(args.role, args.endpoint, args.once)


if __name__ == '__main__':
    main()
