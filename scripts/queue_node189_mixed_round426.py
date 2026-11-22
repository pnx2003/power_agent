"""Overlap registered TB/Claw groups with node189's live SkillsBench workers."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import queue_main_ablation_round404 as old
from scripts.queue_skills_tuning_round416 import read, write, model_state

RUN = ROOT / 'artifacts/node189_mixed_round426_20261030'
PYTHON = ROOT / 'artifacts/clawarena_team_env_round305/bin/python'
ENDPOINT = 'http://127.0.0.1:18600'


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN / 'registration.json').exists():
        return read(RUN / 'registration.json')
    allocation = old.prepare()
    selections = [('terminalbench', 'fixed_explore', 777),
                  ('clawarena', 'main_claw404', 888),
                  ('clawarena', 'fixed_base', 888),
                  ('clawarena', 'fixed_explore', 888)]
    jobs = []
    for index, (benchmark, policy, seed) in enumerate(selections):
        job = dict(next(j for j in allocation['jobs'] if
                        (j['benchmark'], j['policy'], j['seed']) == (benchmark, policy, seed)))
        job.update(mixed_gateway_port=25960 + index,
                   mixed_workers=6 if benchmark == 'terminalbench' else 2)
        jobs.append(job)
    registration = dict(at=time.time(), jobs=jobs, endpoint=ENDPOINT,
                        physical_request_cap=12, skillsbench_unchanged=True,
                        image='imgc-0a9mg5mbmb15pawcw for the covered83 TB tasks',
                        placement='Run this coordinator on node189; reuse original result folders and locks.',
                        ignores_resident_gpu_processes=True)
    write(RUN / 'registration.json', registration)
    return registration


def check_host():
    status = read(ROOT / 'artifacts/skills_tuning_round416_20261029/189/status.json')
    expected = status.get('host')
    if not expected:
        expected = read(old.RUN / 'node189/status.json').get('host')
    if not expected or socket.gethostname() != expected:
        raise SystemExit('Run on node189 itself; --prepare and --dry-run are safe on the current host.')


def command(job):
    cmd = old.command(job, ENDPOINT)
    cmd[cmd.index('--concurrency') + 1] = str(job['mixed_workers'])
    cmd[cmd.index('--gateway-port') + 1] = str(job['mixed_gateway_port'])
    return cmd


def run():
    check_host()
    registration = prepare()
    with (RUN / 'queue.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        previous = read(RUN / 'status.json')
        active = {k: v for k, v in previous.get('active', {}).items() if old.process_live(v)}
        attempts = previous.get('attempts', {})
        last = {}
        while True:
            for name, pid in list(active.items()):
                if not old.process_live(pid):
                    active.pop(name)
                    last[name] = time.time()
            ready = model_state(ENDPOINT)
            rows = []
            for job in registration['jobs']:
                done = old.complete(job)
                busy = old.job_busy(job)
                folder = old.folder(job)
                completed = (read(folder / 'terminal_scores.json').get('valid', 0)
                             if job['benchmark'] == 'terminalbench' else
                             len(list(folder.glob('runs/run_*/*/metadata.json'))))
                rows.append(dict(id=job['id'], complete=done, completed=completed,
                                 planned=job['tasks'], owned_elsewhere=busy and job['id'] not in active))
                if done or busy or job['id'] in active or not ready.get('ready'):
                    continue
                if attempts.get(job['id'], 0) >= 3 or time.time() - last.get(job['id'], 0) < 120:
                    continue
                env = old.environment('node189')
                env.update(AGENTBAY_KEY_IDS='9a2e2d,94825e,f16e72,600b0c,580916,798cc7',
                           AGENTBAY_KEY_SOFT_CAP='64', GOMAXPROCS='2', TOKIO_WORKER_THREADS='1')
                with (RUN / (job['id'] + '.log')).open('a') as log:
                    child = subprocess.Popen(command(job), cwd=ROOT, env=env,
                                             stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                             start_new_session=True)
                active[job['id']] = child.pid
                attempts[job['id']] = attempts.get(job['id'], 0) + 1
            finished = all(row['complete'] for row in rows)
            exhausted = [row['id'] for row in rows if not row['complete']
                         and row['id'] not in active and not row['owned_elsewhere']
                         and attempts.get(row['id'], 0) >= 3]
            write(RUN / 'status.json', dict(at=time.time(), host=socket.gethostname(), pid=os.getpid(),
                  phase='finished' if finished else 'running', active=active, jobs=rows,
                  attempts=attempts, needs_attention=exhausted, model=ready,
                  physical_request_cap=12, skillsbench_unchanged=True))
            if finished:
                return
            time.sleep(20)


def guard():
    check_host()
    prepare()
    with (RUN / 'guard.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Node189 mixed queue is already running.', flush=True)
            return
        write(RUN / 'guard_status.json', dict(pid=os.getpid(), host=socket.gethostname(), at=time.time()))
        while True:
            subprocess.run([str(PYTHON), '-u', str(Path(__file__).resolve()), '--run'], cwd=ROOT)
            if read(RUN / 'status.json').get('phase') == 'finished':
                return
            time.sleep(30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--guard', action='store_true')
    args = parser.parse_args()
    if args.prepare or args.dry_run:
        registration = prepare()
        print(json.dumps(dict(jobs=[dict(id=j['id'], tasks=j['tasks'], workers=j['mixed_workers'],
                              complete=old.complete(j), busy=old.job_busy(j), command=command(j))
                              for j in registration['jobs']], cap=12, model_calls=0, vm_allocations=0), indent=2))
    elif args.guard:
        guard()
    elif args.run:
        run()
    else:
        parser.error('Use --prepare, --dry-run, --run or --guard')
