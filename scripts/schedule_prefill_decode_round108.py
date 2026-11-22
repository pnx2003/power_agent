"""Time-share a live zero-output prefill sweep with long decoding requests.

SIGSTOP only stops the local submitter; all existing HTTP/model work is retained.
The model server and decoding actors are never stopped or restarted.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import time

ROOT=Path('/cpfs01/pnx/power_agent')
OUT=ROOT/'artifacts/historical_selection_round108_20261015'


def alive(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False


def other_work():
    # The remaining registered formal actor has a real PID, not just a queue flag.
    if alive(865551):return True
    for p in OUT.glob('runner_*.json'):
        d=json.loads(p.read_text())
        if d.get('variants')!=['point_direct'] and d.get('phase')=='running' and alive(d['pid']):return True
    return False


def main(pid):
    state=dict(pid=os.getpid(),point_pid=pid,started_at=datetime.now(timezone.utc).isoformat(),
               mode='10 seconds prefill admission / 30 seconds decode',cycles=0)
    def record(phase):
        state.update(phase=phase,updated_at=datetime.now(timezone.utc).isoformat())
        p=OUT/'point_scheduling_control.json'
        p.write_text(json.dumps(state,indent=2)+'\n')
    try:
        while alive(pid):
            if other_work():
                os.kill(pid,signal.SIGSTOP);record('decoding_window');time.sleep(30)
                if not alive(pid):break
                os.kill(pid,signal.SIGCONT);record('prefill_window');time.sleep(10)
            else:
                os.kill(pid,signal.SIGCONT);record('no_other_decoding_work');time.sleep(10)
            state['cycles']+=1
        record('point_process_terminal')
    finally:
        if alive(pid):os.kill(pid,signal.SIGCONT)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);a=p.parse_args();main(a.pid)
