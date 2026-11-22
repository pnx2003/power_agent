"""Split the existing full81 method/ablation campaign across two model hosts."""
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
RUN = ROOT/'artifacts/skills_resume_round389_20261027'
OLD = ROOT/'artifacts/progress_confirmation_round375_20261025/jobs'
PYTHON = str(ROOT/'artifacts/clawarena_team_env_round305/bin/python')
POLICIES = {
    'local': ['ablate_error_types', 'typed_adaptive_stall', 'fixed_explore', 'fixed_t080_p050'],
    'remote': ['typed_no_loop', 'ablate_adaptive_strength', 'ablate_precision_action'],
}


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write(path, obj):
    obj['at'] = dt.datetime.now(dt.timezone.utc).isoformat()
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2)+'\n')
    temp.replace(path)


def ready(endpoint):
    try:
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with op.open(endpoint+'/health', timeout=3) as r:
            if r.status != 200:
                return False
        with op.open(endpoint+'/model_info', timeout=3) as r:
            return Path(json.load(r).get('model_path', '')).name == 'Qwen3.5-35B-A3B'
    except OSError:
        return False


class AdoptedChild:
    def __init__(self, pid):
        self.pid = pid
        self.returncode = None

    def poll(self):
        try:
            state = Path(f'/proc/{self.pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
            if state != 'Z':
                return None
        except FileNotFoundError:
            pass
        self.returncode = 0
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', choices=POLICIES, required=True)
    parser.add_argument('--endpoint', default='http://127.0.0.1:18600')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--parallel-batches', type=int, choices=(1, 2, 3, 4), default=1)
    args = parser.parse_args()
    if not args.endpoint.startswith(('http://127.0.0.1:', 'http://localhost:')):
        parser.error('Use this model host\'s local endpoint.')
    directory = RUN/args.role
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'queue.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('This queue is already running.', flush=True)
            return
        env = dict(os.environ)
        for k in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
            env.pop(k, None)
        base = [PYTHON, '-u', str(ROOT/'scripts/run_skills_resume_round389.py'),
                '--model', 'Qwen/Qwen3.5-35B-A3B', '--run-dir', str(directory),
                '--benchmark', 'skillsbench', '--seed', '111', '--endpoints', args.endpoint,
                '--concurrency', '12', '--per-endpoint-cap', '12']
        subprocess.run(base+['--prepare'], env=env, cwd=ROOT, check=True)
        (directory/'jobs').mkdir(exist_ok=True)
        for policy in POLICIES[args.role]:
            target = directory/'jobs'/f'skillsbench_{policy}_s111'
            prior = OLD/f'skills_{policy}_s111'
            if prior.exists() and not target.exists():
                target.symlink_to(prior)
        write(directory/'allocation.json', dict(role=args.role, policies=POLICIES[args.role],
              seed=111, endpoint=args.endpoint, concurrency=12,
              rule='Preserve every valid result including zero; retry missing infrastructure outcomes only.'))
        if args.prepare_only:
            return
        outcomes, active, attempts = [], {}, {}
        pending = list(POLICIES[args.role])
        # A scheduler restart adopts runners; it does not restart live trials.
        for item in read(directory/'status.json').get('active', []):
            pid, policy = item['pid'], item['policy']
            try:
                argv = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
            except FileNotFoundError:
                continue
            if (policy in pending and str(directory).encode() in argv
                    and any(a.endswith(b'/run_skills_resume_round389.py') for a in argv)):
                child = AdoptedChild(pid)
                if child.poll() is None:
                    active[policy] = child
                    attempts[policy] = item['attempt']
                    pending.remove(policy)
        while pending or active:
            for policy, child in list(active.items()):
                if child.poll() is None:
                    continue
                del active[policy]
                rows = read(directory/'jobs'/f'skillsbench_{policy}_s111'/'manifest.json').get('rows', [])
                valid = sum(bool(r.get('valid')) for r in rows)
                if valid == 81 or attempts[policy] >= 3:
                    outcomes.append(dict(policy=policy, valid=valid, planned=81, exit_code=child.returncode))
                else:
                    pending.append(policy)
            backend_ready = ready(args.endpoint)
            while pending and backend_ready and len(active) < args.parallel_batches:
                policy = pending.pop(0)
                folder = directory/'jobs'/f'skillsbench_{policy}_s111'
                rows = read(folder/'manifest.json').get('rows', [])
                valid = sum(bool(r.get('valid')) for r in rows)
                if rows and valid == len(rows):
                    outcomes.append(dict(policy=policy, valid=valid, planned=len(rows)))
                    continue
                attempts[policy] = attempts.get(policy, 0)+1
                port = (19700 if args.role == 'local' else 19800)+POLICIES[args.role].index(policy)
                print(dt.datetime.now(dt.timezone.utc).isoformat(), policy, 'attempt', attempts[policy], flush=True)
                with (directory/f'{policy}.log').open('a') as log:
                    active[policy] = subprocess.Popen(base+['--policy', policy, '--gateway-port', str(port)],
                        env=env, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            snapshots = []
            for policy, child in active.items():
                folder = directory/'jobs'/f'skillsbench_{policy}_s111'
                progress = read(folder/'progress.json')
                snapshots.append(dict(policy=policy, pid=child.pid, attempt=attempts[policy],
                     counts=progress.get('counts'), workers=progress.get('workers'),
                     valid=progress.get('scores', {}).get('thought05', {}).get('valid', 0)))
            write(directory/'status.json', dict(phase='running' if backend_ready else 'waiting_for_model',
                  endpoint=args.endpoint, concurrency=12, parallel_batches=args.parallel_batches,
                  active=snapshots, pending=pending, outcomes=outcomes))
            if pending or active:
                time.sleep(15)
        write(directory/'status.json', dict(phase='finished' if all(o['valid'] == o['planned'] for o in outcomes)
              else 'needs_attention', outcomes=outcomes))


if __name__ == '__main__':
    main()
