"""Run a temperature sweep after a full job, one job at a time per endpoint."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

from scripts.run_tb21_qwen36_v65_refill import probe_rescore


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def finished_full_job(path):
    result = path / 'result.json'
    if not result.exists():
        return False
    data = json.loads(result.read_text())
    stats = data.get('stats', {})
    return bool(data.get('finished_at')
                and stats.get('n_completed_trials', 0) >= data['n_total_trials']
                and stats.get('n_pending_trials', 0) == 0
                and stats.get('n_running_trials', 0) == 0
                and stats.get('n_cancelled_trials', 0) == 0)


def process_matches(pid, job_name):
    path = Path(f'/proc/{pid}/cmdline')
    try:
        return job_name in path.read_text()
    except FileNotFoundError:
        return False


def optional_stage_fits(remaining_sec, previous_duration_sec):
    return remaining_sec >= 1.1 * max(3600, previous_duration_sec) + 1800


def run(plan_path):
    plan = json.loads(plan_path.read_text())
    state_path = Path(plan['state_file'])
    state = dict(status='waiting_current', updated_at=utcnow(),
                 current_job=plan['previous_job'], stages=[])

    def save():
        state['updated_at'] = utcnow()
        temporary = state_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(state_path)

    deadline = datetime.fromisoformat(plan['start_deadline']).timestamp()
    previous = Path(plan['previous_job'])
    save()
    while process_matches(plan['previous_pid'], previous.name):
        if time.time() >= deadline:
            state['status'] = 'expired_before_current_finished'
            save()
            return
        time.sleep(30)
    if not finished_full_job(previous):
        state['status'] = 'blocked_previous_job_incomplete'
        save()
        return
    previous_duration = time.time() - datetime.fromisoformat(plan['previous_started_at']).timestamp()
    for spec in plan['stages']:
        remaining = deadline - time.time()
        record = dict(job=spec['job'], temperature=spec['temperature'],
                      remaining_start_window_sec=remaining,
                      estimated_duration_sec=previous_duration)
        state['stages'].append(record)
        if remaining <= 0 or (spec['optional'] and not optional_stage_fits(remaining, previous_duration)):
            record.update(status='skipped_insufficient_start_window', finished_at=utcnow())
            save()
            continue
        state['status'] = 'checking_endpoint'
        record['status'] = 'checking_endpoint'
        save()
        try:
            record['endpoint_probe'] = probe_rescore(plan['api_base'], spec['temperature'])
        except Exception as error:
            record.update(status='endpoint_probe_failed', error_type=type(error).__name__, message=str(error))
            state['status'] = 'blocked_endpoint_probe'
            save()
            return
        if time.time() >= deadline:
            record['status'] = 'skipped_start_window_expired'
            save()
            continue
        command = ['bash', plan['runner'], '--config-plan', spec['config_plan'], '--run']
        started = time.time()
        with Path(spec['log']).open('ab') as output:
            process = subprocess.Popen(command, cwd=plan['root'], start_new_session=True,
                                       stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
        Path(spec['log']).with_suffix('.pid').write_text(str(process.pid) + '\n')
        record.update(status='running', pid=process.pid, started_at=utcnow())
        state.update(status='running_temperature', current_job=spec['job'])
        save()
        # The 48h window controls new starts. Already-running work finishes
        # normally; do not cancel trials merely because the window has elapsed.
        while process.poll() is None:
            time.sleep(30)
        previous_duration = time.time() - started
        record.update(returncode=process.returncode, finished_at=utcnow(),
                      elapsed_sec=previous_duration)
        if process.returncode != 0 or not finished_full_job(Path(spec['job'])):
            record['status'] = 'failed_or_incomplete'
            state['status'] = 'blocked_temperature_job_incomplete'
            save()
            return
        record['status'] = 'completed'
        save()
    state['status'] = 'finished_queue'
    save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    run(parser.parse_args().plan)
