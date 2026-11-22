"""Keep two explicit backend queues supplied for a day, with shared12-slot admission.

Essential jobs run methods first, then matched controls and detector baselines.
Reserve jobs are started only if the essential queue finishes before the horizon.
No model server is started/restarted and no completed result is overwritten.
"""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

ROOT = Path('/cpfs01/pnx/power_agent')
RUN = ROOT/'artifacts/day_queue_round387_20261026'
PYTHON = str(ROOT/'artifacts/clawarena_team_env_round305/bin/python')
METHODS = ['claw_focus386', 'claw_temperature386', 'claw_loop_escape386',
           'claw_loop_focus386', 'claw_precision386']
BASELINES = ['baseline_recent_window5', 'baseline_normalized_cycle5', 'baseline_sentry_gate5']


def now():
    return dt.datetime.now(dt.timezone.utc)


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2)+'\n')
    temp.replace(path)


def build_plan(role, horizon):
    seed, other = (333, 555) if role == 'newnode' else (444, 666)
    endpoint = 'http://127.0.0.1:18600' if role == 'newnode' else 'http://127.0.0.1:18610'
    methods_dir = (ROOT/'artifacts/claw_followup_round386_20261026' if role == 'newnode'
                   else RUN/role/'methods')
    baselines_dir = RUN/role/'detectors'
    jobs = []

    def add(policy, s, phase, reserve=False):
        detector = policy in BASELINES
        directory = baselines_dir if detector else methods_dir
        jobs.append(dict(id=f'clawarena_{policy}_s{s}', policy=policy, seed=s, phase=phase,
                         reserve=reserve, directory=str(directory),
                         runner='run_detector_baseline_round387.py' if detector else 'run_claw_variants_round386.py',
                         gateway_port=(20200 if role == 'newnode' else 20300)+len(jobs)))

    for policy in METHODS+['typed_adaptive_stall', 'ablate_error_types']:
        add(policy, seed, 'methods')
    for policy in ['claw_focus386', 'claw_temperature386']:
        add(policy, other, 'methods')
    for policy in ['action_cool_presence0', 'fixed_t080_p050']:
        add(policy, seed, 'controls')
    add('fixed_explore', other, 'controls')
    if role == 'local':
        add('fixed_explore', seed, 'controls')
    for policy in BASELINES:
        add(policy, seed, 'baselines')
    for policy in ['claw_loop_escape386', 'claw_loop_focus386', 'claw_precision386']:
        add(policy, other, 'reserve_methods', True)
    for policy in BASELINES:
        add(policy, other, 'reserve_baselines', True)
    return dict(role=role, created_at=now().isoformat(), minimum_until=horizon,
                endpoint=endpoint, concurrency=12, max_overlapping_batches=2,
                overlap_rule='Start the next same-phase batch only when an active batch has at most3 incomplete scenarios.',
                target='Keep enough authorized work until the horizon; finish active/essential jobs without cancelling trials. Reserve jobs fill an early finish.',
                interpretation='All predeclared methods and controls are reported. Extra seeds are replication/exploration, not selection of the best seed.',
                jobs=jobs)


def folder(job):
    return Path(job['directory'])/'jobs'/job['id']


def complete(job):
    result = read(folder(job)/'terminal.json')
    return result.get('phase') == 'finished' and result.get('completed_units') == 19


def ready(endpoint):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(endpoint+'/health', timeout=4) as response:
            if response.status != 200:
                return False
        with opener.open(endpoint+'/model_info', timeout=4) as response:
            return Path(json.load(response).get('model_path', '')).name == 'Qwen3.5-35B-A3B'
    except OSError:
        return False


def environment():
    env = dict(os.environ, TOKENIZERS_PARALLELISM='false', RAYON_NUM_THREADS='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        env.pop(key, None)
    return env


def command(plan, job):
    return [PYTHON, '-u', str(ROOT/'scripts'/job['runner']), '--model', 'Qwen/Qwen3.5-35B-A3B',
            '--run-dir', job['directory'], '--benchmark', 'clawarena', '--policy', job['policy'],
            '--seed', str(job['seed']), '--endpoints', plan['endpoint'], '--concurrency', '12',
            '--per-endpoint-cap', '12', '--gateway-port', str(job['gateway_port'])]


def can_overlap(active_jobs):
    return bool(active_jobs) and all(
        read(folder(j)/'progress.json').get('completed_scenarios', 0) >= 16 for j in active_jobs)


def process_alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def run(role):
    directory = RUN/role
    plan = read(directory/'plan.json')
    with (directory/'coordinator.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('This day queue already has a coordinator; leaving it running.', flush=True)
            return
        node_lock = None
        if role == 'newnode':
            node_lock = (ROOT/'artifacts/gated_recovery_round384_20261026/queue.lock').open('a')
            write(directory/'status.json', dict(at=now().isoformat(), phase='waiting_for_existing_node_queue'))
            # This is a background coordinator; the model is not blocked by this wait.
            fcntl.flock(node_lock, fcntl.LOCK_EX)
        state = read(directory/'state.json')
        active = {}
        # A restarted coordinator adopts its own still-running child runners.
        for job in plan['jobs']:
            record = state.get(job['id'], {})
            pid = record.get('pid')
            if record.get('phase') == 'running' and pid:
                proc = Path(f'/proc/{pid}')
                if process_alive(pid) and str(ROOT/'scripts'/job['runner']).encode() in proc.joinpath('cmdline').read_bytes():
                    active[job['id']] = (None, job, pid)
        while True:
            for identifier, (child, job, pid) in list(active.items()):
                alive = child.poll() is None if child else process_alive(pid)
                if alive:
                    continue
                state[identifier].update(phase='finished' if complete(job) else 'needs_attention',
                                         finished_at=now().isoformat())
                if child:
                    state[identifier]['exit_code'] = child.returncode
                del active[identifier]
            essential_pending = [j for j in plan['jobs'] if not j['reserve'] and not complete(j)
                                 and state.get(j['id'], {}).get('phase') != 'needs_attention']
            allow_reserves = not essential_pending and now() < dt.datetime.fromisoformat(plan['minimum_until'])
            pending = [j for j in plan['jobs'] if not complete(j) and j['id'] not in active
                       and state.get(j['id'], {}).get('phase') != 'needs_attention'
                       and (not j['reserve'] or allow_reserves)]
            if not active and not pending:
                phase = 'complete' if now() >= dt.datetime.fromisoformat(plan['minimum_until']) else 'queue_exhausted_before_horizon'
                write(directory/'state.json', state)
                write(directory/'status.json', dict(at=now().isoformat(), phase=phase,
                      complete_jobs=sum(complete(j) for j in plan['jobs']), state=state))
                return
            backend_ready = ready(plan['endpoint'])
            if pending and backend_ready and len(active) < 2:
                next_job = pending[0]
                active_jobs = [j for _, j, _ in active.values()]
                if (not active_jobs or (all(j['phase'] == next_job['phase'] for j in active_jobs)
                                        and can_overlap(active_jobs))):
                    logpath = directory/'logs'/f"{next_job['id']}.log"
                    logpath.parent.mkdir(parents=True, exist_ok=True)
                    with logpath.open('a') as log:
                        child = subprocess.Popen(command(plan, next_job), cwd=ROOT, env=environment(),
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    state[next_job['id']] = dict(phase='running', pid=child.pid, started_at=now().isoformat())
                    active[next_job['id']] = (child, next_job, child.pid)
            write(directory/'state.json', state)
            write(directory/'status.json', dict(at=now().isoformat(), phase='running' if backend_ready else 'waiting_for_server',
                  endpoint=plan['endpoint'], concurrency=12, minimum_until=plan['minimum_until'],
                  active=[dict(id=j['id'], pid=pid, progress=read(folder(j)/'progress.json')) for _, j, pid in active.values()],
                  pending_jobs=len(pending), complete_jobs=sum(complete(j) for j in plan['jobs']),
                  failed_jobs=sum(s.get('phase') == 'needs_attention' for s in state.values())))
            time.sleep(15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', choices=('local', 'newnode'), required=True)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    directory = RUN/args.role
    if not (directory/'plan.json').exists():
        # The declared duration is a minimum target, not permission to cancel work.
        horizon = (now()+dt.timedelta(hours=24)).isoformat()
        write(directory/'plan.json', build_plan(args.role, horizon))
    if args.prepare:
        plan = read(directory/'plan.json')
        print(json.dumps(dict(role=args.role, minimum_until=plan['minimum_until'],
              essential_jobs=sum(not j['reserve'] for j in plan['jobs']), reserve_jobs=sum(j['reserve'] for j in plan['jobs']))))
    else:
        run(args.role)


if __name__ == '__main__':
    main()
