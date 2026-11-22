"""Adopt running trials and fill the configured task slots on each model host."""
import collections
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

R = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(R))
from scripts import recover_method_round627 as repair

D = repair.D


def live(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def prepare():
    if (D/'acceleration.json').exists():
        return repair.read(D/'acceleration.json')
    owner = repair.read(D/'coordinator_supervisor.json')
    os.kill(owner['child_pid'], signal.SIGSTOP)
    # Only the dispatch loop is paused; all existing trial supervisors keep running.
    previous = repair.read(D/'registration.json')
    state = repair.read(D/'status.json')
    repair.write(D/'registration_before_acceleration.json', previous)
    repair.write(D/'status_before_acceleration.json', state)
    preserved = []
    shards = []
    for job in previous['jobs']:
        spec = repair.read(Path(job['folder'])/'job.json')
        if job['id'] in state['active'] or repair.score_rows(spec):
            preserved.append(job)
            continue
        selection = repair.read(Path(job['folder'])/'selection.json')
        for index in range(0, len(spec['tasks']), 4):
            tasks = spec['tasks'][index:index+4]
            name = job['id']+f'_part{index//4:02d}'
            folder = D/'jobs'/name
            def relocate(value):
                if isinstance(value, str):
                    return value.replace(job['folder'], str(folder))
                if isinstance(value, dict):
                    return {k:relocate(v) for k,v in value.items()}
                if isinstance(value, list):
                    return [relocate(v) for v in value]
                return value
            cloned = relocate(copy.deepcopy(spec))
            cloned.update(id=name, folder=str(folder), tasks=tasks,
                          seed_tasks=spec.get('seed_tasks', spec['tasks']),
                          concurrency=1, live_trial_limit=1,
                          per_backend_live_trial_limit=1, environment_preparation_limit=1,
                          port=25000+len(shards))
            repair.write(folder/'job.json', cloned)
            repair.write(folder/'selection.json', dict(original_folder=job['original_folder'],
                parent_job=job['id'], tasks={t:selection['tasks'][t] for t in tasks}))
            shards.append(dict(job, id=name, folder=str(folder), planned=len(tasks), workers=1,
                               parent_job=job['id']))
    # Fault repairs first, then interleave unfinished benchmark batches.
    faults = [j for j in shards if 'outage' in j['id']]
    groups = collections.defaultdict(collections.deque)
    for job in shards:
        if job not in faults:
            groups[job['domain']].append(job)
    ordered = []
    while any(groups.values()):
        for group in groups.values():
            if group:
                ordered.append(group.popleft())
    jobs = preserved+faults+ordered
    def roster(rows):
        return collections.Counter((j['original_folder'], t)
            for j in rows for t in repair.read(Path(j['folder'])/'job.json')['tasks'])
    assert roster(jobs) == roster(previous['jobs'])
    assert all(n == 1 for n in roster(jobs).values())
    # A shard keeps the full seed roster and all original method/budget fields.
    checked = []
    for job in shards:
        parent = next(j for j in previous['jobs'] if j['id'] == job['parent_job'])
        old = repair.read(Path(parent['folder'])/'job.json')
        new = repair.read(Path(job['folder'])/'job.json')
        for key in ['model', 'policy', 'seed', 'seed_tasks', 'all_audio_tasks',
                    'policy_overrides', 'progress_profile', 'claw_schedule593',
                    'total_output_budget', 'source_snapshot', 'skills509', 'automation468']:
            assert old.get(key) == new.get(key), (job['id'], key)
        checked.append(job['id'])
    repair.write(D/'registration.json', dict(jobs=jobs))
    value = dict(at=time.time(), old_manager_pid=owner['child_pid'],
                 old_supervisor_pid=owner['supervisor_pid'], adopted=state['active'],
                 task_slots_per_host=3, native_request_cap_per_host=12,
                 task_count=sum(j['planned'] for j in jobs), shard_count=len(shards),
                 validated_shards=checked,
                 policy='Preserve running trials. Split only unstarted jobs; retain full seed rosters and original per-task methods/budgets. Dispatch all repair phases together.')
    repair.write(D/'acceleration.json', value)
    return value


def run():
    config = prepare()
    jobs = repair.read(D/'registration.json')['jobs']
    active = {name:dict(info, adopted=True) for name,info in config['adopted'].items()
              if live(info['supervisor_pid'])}
    finished = config.get('finished_workers', {})
    processes = {}
    while True:
        capacity = repair.read(D/'dispatch_capacity.json').get('task_slots_per_host', 8)
        rows = repair.report(jobs)
        counts = {row['id']:row['completed'] for row in rows}
        for name,info in list(active.items()):
            proc = processes.get(name)
            done = proc.poll() is not None if proc else not live(info['supervisor_pid'])
            if done:
                finished[name] = dict(info, at=time.time(),
                    completed=counts[name], exit_code=proc.returncode if proc else
                    repair.read(Path(next(j['folder'] for j in jobs if j['id']==name))/'supervisor.json').get('exit_code'))
                del active[name]
        pending = [j for j in jobs if counts[j['id']] < j['planned']
                   and j['id'] not in active and j['id'] not in finished]
        occupied = collections.Counter()
        for job in jobs:
            if job['id'] in active:
                occupied[active[job['id']]['host']] += job['workers']
        for host in repair.HOSTS:
            if occupied[host] >= capacity or not repair.health(host):
                continue
            for job in list(pending):
                if occupied[host]+job['workers'] > capacity:
                    continue
                if job['domain']=='claw' and not repair.health_audio():
                    continue
                folder = Path(job['folder'])
                spec = repair.read(folder/'job.json')
                spec.update(endpoint=host, endpoints=[host], endpoint_caps538={host:12})
                repair.write(folder/'job.json', spec)
                with (folder/'dispatch.log').open('ab') as log:
                    proc = subprocess.Popen([str(repair.PY),str(R/'scripts/process_supervisor_round457.py'),
                        '--state',str(folder/'supervisor.json'),'--',str(repair.PY),
                        str(R/'scripts/run_priority_job_round593.py'),'--job',str(folder/'job.json')],
                        cwd=R,env=repair.environment(),stdin=subprocess.DEVNULL,
                        stdout=log,stderr=log,start_new_session=True)
                processes[job['id']] = proc
                active[job['id']] = dict(supervisor_pid=proc.pid,host=host,adopted=False)
                pending.remove(job)
                occupied[host] += job['workers']
                if occupied[host] >= capacity:
                    break
        repair.write(D/'status.json', dict(at=time.time(),manager_pid=os.getpid(),
            accelerated=True, task_slots_per_host=capacity, occupied_slots=dict(occupied),
            active=active,jobs=[dict(id=j['id'],completed=counts[j['id']],
                planned=j['planned'],domain=j['domain']) for j in jobs],finished_workers=finished))
        if not active and not pending:
            repair.write(D/'acceleration_finished.json', dict(at=time.time(),
                complete=all(counts[j['id']]>=j['planned'] for j in jobs),workers=finished))
            # The old follow-up monitor then performs its final resume/report/cleanup pass.
            for pid in config.get('retired_supervisors', []):
                if live(pid):
                    os.kill(pid, signal.SIGTERM)
            os.kill(config['old_supervisor_pid'], signal.SIGTERM)
            return
        time.sleep(10)


if __name__ == '__main__':
    run()
