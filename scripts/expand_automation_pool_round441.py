"""Resume only unfinished AutomationBench tasks with an elastic96-slot pool."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import queue_automationbench_round439 as queue
from scripts.queue_skills_tuning_round416 import read, write, environment
from scripts.shared_endpoint_actor_reservations import process_live

RUN = ROOT / 'artifacts/elastic_utilization_round441_20261031'


def stop(pid):
    if process_live(pid):
        os.kill(pid, signal.SIGTERM)


def main():
    RUN.mkdir(exist_ok=True)
    if (RUN / 'applied.json').exists():
        raise SystemExit('Expansion already applied; inspect live state instead of repeating it.')
    state = read(queue.RUN / 'status.json')
    registration = read(queue.RUN / 'registration.json')
    write(RUN / 'registration_before.json', registration)
    write(RUN / 'controller_before.json', state)
    completed_before = {a['name']: read(Path(a['folder']) / 'selected_results.json').get('valid', 0)
                        for a in registration['arms']}
    stop(state['pid'])
    for _ in range(100):
        if not process_live(state['pid']):
            break
        time.sleep(.05)
    # Finished task journals are flushed per completed official rollout. Keep
    # those records, and retain interrupted attempts as unscored infrastructure.
    for name, pid in state['active'].items():
        args = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
        assert any(a.endswith(b'/run_automationbench_round439.py') for a in args)
        stop(pid)
    for _ in range(100):
        if not any(process_live(pid) for pid in state['active'].values()):
            break
        time.sleep(.05)
    registration.update(task_concurrency_per_arm=96, full_launch_generation=1,
        elastic_pool441=dict(at=time.time(), physical_cap_per_host=12, total_physical_cap=96,
            admission='Reserve the least occupied physical host before generation; no duplicate inner reservation.',
            completed_tasks_reused=True, interrupted_attempts_remain_unscored=True))
    write(queue.RUN / 'registration.json', registration)
    state['active'] = {}
    replacements = {}
    for arm in registration['arms']:
        old_pid = state['gateways'][arm['name']]
        stop(old_pid)
        time.sleep(.5)
        replacements[arm['name']] = queue.launch_gateway(arm).pid
        print('GATEWAY', arm['name'], old_pid, '->', replacements[arm['name']], flush=True)
    state['gateways'] = replacements
    write(queue.RUN / 'status.json', state)
    with (queue.RUN / 'queue.log').open('a') as log:
        controller = subprocess.Popen([queue.GATEWAY_PY, '-u', str(ROOT / 'scripts/queue_automationbench_round439.py')],
            cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    receipt = dict(at=time.time(), controller_pid=controller.pid, gateways=replacements,
        completed_before=completed_before, task_slots_per_arm=96,
        physical_cap_per_host=12, total_physical_cap=96,
        old_official_rollout_pids=read(RUN / 'controller_before.json')['active'],
        unfinished_attempts_restarted=True, completed_zero_scores_preserved=True)
    write(RUN / 'applied.json', receipt)
    print(receipt)


if __name__ == '__main__':
    main()
