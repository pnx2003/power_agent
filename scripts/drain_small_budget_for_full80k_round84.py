"""Stop superseded admissions while preserving live actors and their outcomes."""
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts.shared_endpoint_actor_reservations import locked_registry, process_live
from scripts.tb21_grounded_repair_round73 import write

STATUS = ROOT/'artifacts/legacy_small_budget_drain_round84_20261013.json'
QUEUES = [ROOT/'artifacts'/name for name in (
    'tb21_full_base_queue_round70_20261013.json',
    'tb21_grounded_repair_queue_round73_20261013.json',
    'tb21_q0_repair_queue_round74_20261013.json',
    'tb21_semantic_repair_queue_round78_20261013.json',
    'tb21_expanded_semantic_queue_round81_20261013.json')]


def main():
    states = []
    stopped_coordinators = []
    cancelled_waiters = []
    for path in QUEUES:
        state = json.loads(path.read_text())
        original = path.with_name(path.stem+'_before_full80k_drain.json')
        if original.exists():
            raise RuntimeError('Preserve already performed drain')
        shutil.copyfile(path,original)
        if process_live(state['pid']):
            os.kill(state['pid'],signal.SIGTERM)
            stopped_coordinators.append(state['pid'])
        states.append((path,state,original))
    for _ in range(30):
        if all(not process_live(pid) for pid in stopped_coordinators):
            break
        time.sleep(.1)
    assert all(not process_live(pid) for pid in stopped_coordinators)
    with locked_registry() as registry:
        reserved = {r['owner_pid'] for r in registry['reservations']}
        for _,state,_ in states:
            for row in state['rows']:
                if row['phase']!='driver_started':
                    continue
                pid = row['pid']
                # Absence of a trial directory before acquire proves this
                # wrapper has made no VM or actor request. Never stop an actor.
                if process_live(pid) and pid not in reserved and not Path(row['outcome']).parent.exists():
                    os.kill(pid,signal.SIGTERM)
                    row.update(phase='admission_cancelled_for_full80k', cancellation_before_VM_and_model=True)
                    cancelled_waiters.append(pid)
    monitor = dict(pid=os.getpid(), phase='draining_live_legacy_actors',
        stopped_admission_coordinators=stopped_coordinators, cancelled_no_call_waiters=cancelled_waiters,
        live_actors_interrupted=False, queues=[str(p) for p,_,_ in states])
    while True:
        active = []
        for path,state,original in states:
            for row in state['rows']:
                if row['phase']=='driver_started':
                    if process_live(row['pid']):
                        active.append(dict(task=row['task'],arm=row['arm'],pid=row['pid'],outcome=row['outcome']))
                    else:
                        row.update(phase='driver_terminal',exit_code=None,adopted_exit_code_unknown=True)
            state.update(pid=os.getpid(),phase='draining_for_full80k' if any(r['phase']=='driver_started' for r in state['rows']) else 'legacy_drained_for_full80k',
                original_coordinator_queue=str(original),new_admissions_disabled=True)
            write(path,state)
        monitor.update(live_actors=active,phase='draining_live_legacy_actors' if active else 'terminal_legacy_drained')
        write(STATUS,monitor)
        if not active:
            return
        time.sleep(15)


if __name__=='__main__':
    main()
