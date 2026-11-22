"""Fallback supervisor for an existing day queue; safe alongside the summary hook.

Run this on the model host. Starting a coordinator early is safe: it waits for
the existing experiment's node lock before launching any additional requests.
"""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/cpfs01/pnx/power_agent')
RUN = ROOT/'artifacts/day_queue_round387_20261026'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write(path, obj):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj, indent=2)+'\n')
    temporary.replace(path)


def coordinator_busy(path):
    with path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def action(busy, status, horizon_passed):
    if busy:
        return 'monitor_existing_coordinator'
    if status.get('phase') in ('complete', 'queue_exhausted_before_horizon'):
        return 'finished' if horizon_passed else 'allocated_queue_exhausted'
    return 'start_or_resume_coordinator'


def supervise(role, once=False):
    directory = RUN/role
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory/'plan.json').exists():
        subprocess.run([sys.executable, str(ROOT/'scripts/day_queue_round387.py'),
                        '--role', role, '--prepare'], cwd=ROOT, check=True)
    plan = read(directory/'plan.json')
    horizon = dt.datetime.fromisoformat(plan['minimum_until'])
    with (directory/'guard.lock').open('a') as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('The fallback supervisor is already running.', flush=True)
            return
        env = dict(os.environ)
        for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
            env.pop(key, None)
        children = []
        launches = 0
        while True:
            # Reap exited coordinator children. Its independent runners are
            # adopted from state.json by the next coordinator if needed.
            children = [child for child in children if child.poll() is None]
            stamp = dt.datetime.now(dt.timezone.utc)
            status = read(directory/'status.json')
            decision = action(coordinator_busy(directory/'coordinator.lock'), status, stamp >= horizon)
            record = dict(at=stamp.isoformat(), guard_pid=os.getpid(), role=role,
                          action=decision, concurrency=12, minimum_until=plan['minimum_until'],
                          coordinator_phase=status.get('phase'), launches=launches)
            if decision == 'start_or_resume_coordinator':
                with (directory/'coordinator.log').open('a') as log:
                    child = subprocess.Popen([sys.executable, '-u', str(ROOT/'scripts/day_queue_round387.py'),
                        '--role', role], cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                children.append(child)
                launches += 1
                record.update(launched_pid=child.pid, launches=launches)
                print(stamp.isoformat(), 'Started/resumed coordinator', child.pid, flush=True)
            write(directory/'guard_status.json', record)
            if decision in ('finished', 'allocated_queue_exhausted'):
                print(stamp.isoformat(), decision, '; completed outcomes will not be rerun.', flush=True)
                return
            if once:
                return
            time.sleep(20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', choices=('newnode', 'local'), default='newnode')
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    supervise(args.role, args.once)
