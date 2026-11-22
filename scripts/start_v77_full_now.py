"""Start v77 remaining tasks immediately after releasing the old v75 workers."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import time


ROOT = Path('/cpfs01/pnx/power_agent')
MANIFEST_PATH = ROOT/'artifacts/v77_full89_launch_20261005.json'
OLD_MANIFEST_PATH = ROOT/'artifacts/v75_full89_launch_20261004.json'


def proc_cmd(pid):
    path = Path(f'/proc/{pid}/cmdline')
    if not path.exists():
        return ''
    return path.read_bytes().replace(b'\0', b' ').decode(errors='replace')


def signal_checked(pid, expected, sig):
    command = proc_cmd(pid)
    if command and expected not in command:
        raise RuntimeError(f'PID {pid} is not the expected process: {command}')
    if command:
        os.kill(pid, sig)
    return bool(command)


def save_json(path, value):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temp.replace(path)


def start_remaining(arm, stage):
    command = ['bash', str(ROOT/'scripts/run_tb21_v77_experience_token_power.sh'),
               '--config-plan', stage['config'], '--run']
    log = Path(stage['log'])
    log.parent.mkdir(parents=True, exist_ok=True)
    stream = log.open('ab')
    process = subprocess.Popen(command, cwd=ROOT, start_new_session=True,
                               stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
    stream.close()
    return process.pid


def main():
    manifest = json.loads(MANIFEST_PATH.read_text())
    old = json.loads(OLD_MANIFEST_PATH.read_text())
    now = datetime.now(timezone.utc).isoformat()
    output = []

    # Stop the previous v75 remaining workers first. Their already completed
    # result directories remain untouched and can still be used for comparison.
    for old_arm in old['arms']:
        state_path = Path(old_arm['queue_state'])
        state = json.loads(state_path.read_text())
        pid = state.get('remaining_pid')
        stopped = signal_checked(pid, 'scripts.run_tb21_v75_cost_aware_token_power', signal.SIGINT) if pid else False
        output.append(dict(host=old_arm['host'], old_remaining_pid=pid,
                           old_worker_signal_sent=stopped))

    # The v77 queue wrappers would start the same remaining job after their
    # pilot gate. Kill only those wrappers; an in-flight 152 pilot child is
    # orphaned and allowed to finish while its remaining 81-task job starts.
    for arm in manifest['arms']:
        pid = arm['queue_pid']
        if proc_cmd(pid):
            signal_checked(pid, 'scripts.queue_v77_experience_full', signal.SIGKILL)

    deadline = time.monotonic()+45
    while time.monotonic() < deadline:
        old_alive = [a['host'] for a in old['arms']
                     if proc_cmd(json.loads(Path(a['queue_state']).read_text()).get('remaining_pid', 0))]
        if not old_alive:
            break
        time.sleep(2)

    for arm in manifest['arms']:
        remaining = next(stage for stage in arm['stages'] if stage['kind'] == 'remaining')
        job = Path(remaining['job'])
        if job.exists() and any(job.glob('*/result.json')):
            raise RuntimeError(f'remaining job already has results: {job}')
        pid = start_remaining(arm, remaining)
        state_path = Path(arm['queue_state'])
        state = json.loads(state_path.read_text())
        state.update(status='running_remaining_manual', queue_pid=None,
                     remaining_pid=pid, started_remaining_at=now,
                     manual_start_reason='user_requested_full_run_without_waiting_for_old_v75')
        state['stages'].append(dict(kind='remaining', job=remaining['job'], pid=pid,
                                    status='running', manual_start=True))
        save_json(state_path, state)
        arm['manual_start'] = True
        arm['remaining_pid'] = pid
        arm['manual_start_at'] = now
        output.append(dict(host=arm['host'], v77_remaining_pid=pid,
                           remaining_job=remaining['job']))
    manifest['manual_start_at'] = now
    manifest['manual_start_reason'] = 'user_requested_full_run_without_waiting_for_old_v75'
    save_json(MANIFEST_PATH, manifest)
    print(json.dumps(dict(started_at=now, old_workers=output[:2],
                          v77_remaining=output[2:]), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
