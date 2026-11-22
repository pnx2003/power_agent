"""Reuse the running v75 pilot, then run its disjoint remaining 73 tasks."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from scripts.queue_v71_action_pool import process_runs_job


def run(plan_path):
    plan = json.loads(plan_path.read_text())
    state_path = Path(plan['state_file'])
    state = dict(status='waiting_pilot', queue_pid=os.getpid(),
                 pilot_job=plan['pilot_job'], remaining_job=plan['remaining_job'])
    stopped = False

    def request_stop(signum, frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def save():
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        temporary = state_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2)+'\n')
        temporary.replace(state_path)

    def stop_requested():
        return stopped or Path(plan['stop_file']).exists()

    save()
    while process_runs_job(plan['pilot_pid'], Path(plan['pilot_job'])):
        if stop_requested():
            os.kill(plan['pilot_pid'], signal.SIGINT)
            state['status'] = 'stop_requested_for_pilot'
            save()
            return
        time.sleep(20)
    stats = json.loads((Path(plan['pilot_job'])/'result.json').read_text())['stats']
    if (stop_requested() or stats['n_cancelled_trials'] or
            stats['n_pending_trials'] or stats['n_running_trials'] or
            stats['n_completed_trials'] != plan['pilot_tasks']):
        state['status'] = 'stopped_or_pilot_incomplete'
        save()
        return
    # Environment/model errors count as completed attempts. No accuracy gate.
    command = ['bash', plan['runner'], '--config-plan', plan['config'], '--run']
    with Path(plan['remaining_log']).open('ab') as output:
        child = subprocess.Popen(command, cwd=plan['root'], start_new_session=True,
                                 stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
    state.update(status='running_remaining73', remaining_pid=child.pid,
                 started_remaining_at=datetime.now(timezone.utc).isoformat())
    save()
    stop_sent = False
    while child.poll() is None:
        if stop_requested() and not stop_sent:
            child.send_signal(signal.SIGINT)
            stop_sent = True
            state['status'] = 'stop_requested_for_remaining'
            save()
        time.sleep(20)
    state['returncode'] = child.returncode
    if stop_sent:
        state['status'] = 'stopped'
    elif child.returncode:
        state['status'] = 'remaining_runner_failed'
    else:
        stats = json.loads((Path(plan['remaining_job'])/'result.json').read_text())['stats']
        state['status'] = ('completed_89_attempts' if stats['n_completed_trials']==73
                           and not stats['n_cancelled_trials'] else 'remaining_incomplete')
    save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    run(parser.parse_args().plan)
