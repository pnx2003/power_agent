"""Run the new eight-task pilot, then drain old inference and run the other 81."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from scripts.queue_v71_action_pool import process_runs_job
from scripts.analyze_v68_results import result_metadata


def run(plan_path):
    plan = json.loads(plan_path.read_text())
    state_path = Path(plan['state_file'])
    state = dict(status='starting', queue_pid=os.getpid(), stages=[])
    stopped = False

    def stop(signum, frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    def requested_stop():
        return stopped or Path(plan['stop_file']).exists()

    def save():
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        tmp = state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state, indent=2)+'\n')
        tmp.replace(state_path)

    save()
    for stage in plan['stages']:
        if stage['kind'] == 'remaining':
            state['status'] = 'waiting_for_previous_v75_capacity'
            save()
            while process_runs_job(plan['previous_pid'], Path(plan['previous_job'])):
                if requested_stop():
                    state['status'] = 'stopped_before_remaining'
                    save()
                    return
                time.sleep(20)
        if requested_stop():
            state['status'] = 'stopped'
            save()
            return
        with Path(stage['log']).open('ab') as output:
            child = subprocess.Popen(['bash', plan['runner'], '--config-plan', stage['config'], '--run'],
                cwd=plan['root'], start_new_session=True, stdin=subprocess.DEVNULL,
                stdout=output, stderr=subprocess.STDOUT)
        record = dict(kind=stage['kind'], job=stage['job'], pid=child.pid, status='running')
        state['stages'].append(record)
        state['status'] = 'running_'+stage['kind']
        save()
        stop_sent = False
        while child.poll() is None:
            if requested_stop() and not stop_sent:
                child.send_signal(signal.SIGINT)
                stop_sent = True
                state['status'] = 'stop_requested'
                save()
            time.sleep(20)
        record['returncode'] = child.returncode
        if stop_sent:
            record['status'] = state['status'] = 'stopped'
            save()
            return
        if child.returncode:
            record['status'] = state['status'] = 'runner_failed'
            save()
            return
        stats = json.loads((Path(stage['job'])/'result.json').read_text())['stats']
        if stats['n_completed_trials'] != stage['tasks'] or stats['n_cancelled_trials']:
            state['status'] = 'incomplete_'+stage['kind']
            save()
            return
        if stage['kind'] == 'pilot':
            problems = []
            exercised = 0
            for path in Path(stage['job']).glob('*/result.json'):
                meta = result_metadata(path)
                error = json.dumps(meta['exception'] or {})
                if any(t in error for t in ('experience target', 'target scores', 'misaligned',
                                             'partial response policy context changed')):
                    problems.append(dict(task=meta['task'], exception=meta['exception']))
                events = path.parent/'agent/cumulative_mcmc_events.jsonl'
                if events.exists():
                    # Frozen-target event appears early; no giant event scan.
                    with events.open() as stream:
                        exercised += 'training_experience_target_frozen' in stream.read(65536)
            record['health'] = dict(reward_used=False, tasks_with_frozen_target=exercised,
                                    scoring_problems=problems)
            if problems or not exercised:
                state['status'] = 'pilot_implementation_problem'
                save()
                return
        record['status'] = 'completed'
        save()
    state['status'] = 'completed_89_attempts'
    save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    run(parser.parse_args().plan)
