"""Resume node189's registered work from a local controller on node169 inference."""
import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import queue_main_ablation_round404 as main
from scripts import queue_skills_tuning_round416 as skills
from scripts import queue_node189_mixed_round426 as mixed

RUN = ROOT / 'artifacts/node169_migration_round427_20261030'
ENDPOINT = 'http://109.22.128.169:18600'


def plan():
    jobs = []
    registration = skills.prepare()
    for block in registration['roles']['189']['blocks'][:2]:
        for policy in block['policies']:
            campaign = skills.RUN / '189' / block['name']
            jobs.append(dict(id=block['name'] + ':' + policy, benchmark='skillsbench',
                campaign=str(campaign), folder=str(campaign / 'jobs' / f'skillsbench_{policy}_s{block["seed"]}'),
                policy=policy, seed=block['seed'], tasks=len(block['tasks']), workers=6, kind='tuning'))
    for job in main.prepare()['jobs']:
        if job['role'] == 'node189' and job['priority'] == 'ablation' and not main.complete(job):
            jobs.append(dict(job, folder=str(main.folder(job)), workers=2, kind='main', original=job))
    for job in mixed.prepare()['jobs']:
        jobs.append(dict(job, folder=str(main.folder(job)), workers=job['mixed_workers'], kind='main', original=job))
    for index, job in enumerate(jobs):
        job['port'] = 26000 + index
    return dict(at=time.time(), endpoint=ENDPOINT, previous_role='189', physical_request_cap=12,
                execution='Local controllers; all generation goes directly to node169.',
                reuse='Original result folders, recipes, seeds, budgets and valid scores retained.', jobs=jobs)


def progress(job):
    folder = Path(job['folder'])
    if job['benchmark'] == 'skillsbench':
        return sum(bool(r.get('valid')) for r in skills.read(folder / 'manifest.json').get('rows', []))
    if job['benchmark'] == 'terminalbench':
        return skills.read(folder / 'terminal_scores.json').get('valid', 0)
    return skills.read(folder / 'terminal.json').get('completed_units', 0)


def complete(job):
    if job['benchmark'] == 'skillsbench':
        return progress(job) >= job['tasks']
    return main.complete(job['original'])


def command(job):
    if job['kind'] == 'tuning':
        return [str(skills.PYTHON), '-u', str(skills.DRIVER), '--campaign', job['campaign'],
                '--policy', job['policy'], '--seed', str(job['seed']), '--endpoint', ENDPOINT,
                '--gateway-port', str(job['port']), '--concurrency', str(job['workers'])]
    cmd = main.command(job['original'], ENDPOINT)
    cmd[cmd.index('--gateway-port') + 1] = str(job['port'])
    cmd[cmd.index('--concurrency') + 1] = str(job['workers'])
    return cmd


def configure_capacity():
    # Every frozen caller uses the same local request registry and physical URL.
    paths = [skills.RUN / '189/endpoint_capacity.json',
             main.RUN / 'local/campaign/endpoint_capacity.json',
             main.RUN / 'node189/campaign/endpoint_capacity.json']
    from scripts.shared_endpoint_actor_reservations import CAP_CONFIG
    for path in [*paths, CAP_CONFIG]:
        value = skills.read(path)
        value.setdefault('endpoint_caps', {})['109.22.128.169:18600'] = 12
        skills.write(path, value)


def run():
    RUN.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        # Also claim the former controllers' locks, so their launchers cannot
        # start a second owner while this migration is active.
        for path in [RUN / 'queue.lock', skills.RUN / '189/queue.lock',
                     main.RUN / 'node189/queue.lock', mixed.RUN / 'queue.lock']:
            lock = stack.enter_context(path.open('a'))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit('Queue is already owned: ' + str(path))
        registration = skills.read(RUN / 'registration.json') or plan()
        skills.write(RUN / 'registration.json', registration)
        configure_capacity()
        for directory in [skills.RUN / '189', main.RUN / 'node189', mixed.RUN]:
            skills.write(directory / 'relocation_round427.json', dict(at=time.time(),
                endpoint=ENDPOINT, status=str(RUN / 'status.json'), controller_host=socket.gethostname()))
        previous = skills.read(RUN / 'status.json')
        active = previous.get('active', {}) if previous.get('host') == socket.gethostname() else {}
        attempts = previous.get('attempts', {})
        last = {}
        while True:
            for name, pid in list(active.items()):
                if not main.process_live(pid):
                    active.pop(name)
                    last[name] = time.time()
            health = skills.model_state(ENDPOINT)
            rows = []
            for job in registration['jobs']:
                folder = Path(job['folder'])
                folder.mkdir(parents=True, exist_ok=True)
                done = complete(job)
                with (folder / 'coordinator.lock').open('a') as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        busy = False
                    except BlockingIOError:
                        busy = True
                rows.append(dict(id=job['id'], benchmark=job['benchmark'], completed=progress(job),
                                 planned=job['tasks'], complete=done, owned_elsewhere=busy and job['id'] not in active))
                if done or busy or job['id'] in active or not health['ready']:
                    continue
                from power_agent.experiment_priority_round428 import seed_admitted
                if job.get('priority') == 'multiseed' and not seed_admitted():
                    continue
                if attempts.get(job['id'], 0) >= 3 or time.time() - last.get(job['id'], 0) < 180:
                    continue
                env = skills.environment()
                with (RUN / (job['id'].replace(':', '_') + '.log')).open('a') as log:
                    child = subprocess.Popen(command(job), cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=log, start_new_session=True)
                active[job['id']] = child.pid
                attempts[job['id']] = attempts.get(job['id'], 0) + 1
                print('START', job['id'], child.pid, ENDPOINT, flush=True)
            finished = all(row['complete'] for row in rows)
            attention = [r['id'] for r in rows if not r['complete'] and r['id'] not in active
                         and not r['owned_elsewhere'] and attempts.get(r['id'], 0) >= 3]
            skills.write(RUN / 'status.json', dict(at=time.time(), pid=os.getpid(), host=socket.gethostname(),
                phase='finished' if finished else ('running' if health['ready'] else 'waiting_for_model'),
                endpoint=ENDPOINT, model=health, active=active, attempts=attempts, jobs=rows,
                needs_attention=attention, physical_request_cap=12))
            if finished:
                return
            time.sleep(20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.dry_run:
        import json
        registration = plan()
        print(json.dumps(dict(registration, model=skills.model_state(ENDPOINT),
            jobs=[dict(j, completed=progress(j), complete=complete(j), command=command(j))
                  for j in registration['jobs']]), indent=2))
    else:
        run()
