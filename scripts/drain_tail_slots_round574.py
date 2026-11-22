"""Finish the tail of admission draining without starting replacement requests."""
import concurrent.futures
import fcntl
import json
import time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent')
D=R/'artifacts/local_qwen36_tp8_round574_20261112'
S=R/'artifacts/qwen36_skills_phase_round560_20261110/local_request_slots'
def hold(index):
    with (S/f'host_0_{index}').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        print('tail slot drained',index,flush=True)
        while True:
            state=json.loads((D/'status.json').read_text())
            if state['phase']!='draining_tp4_requests' or state.get('slots_held',0)>=index:
                break
            time.sleep(.2)
        print('handoff to migration',index,flush=True)
if __name__=='__main__':
    state=json.loads((D/'status.json').read_text())
    if state['phase']=='draining_tp4_requests':
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(hold,range(state['slots_held']+1,12)))
