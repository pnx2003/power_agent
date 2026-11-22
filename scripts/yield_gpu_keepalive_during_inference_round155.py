"""Temporarily yield ancillary keepalive workers while real inference is busy.

The existing workers and their memory remain intact. Resume on low real GPU
activity, normal exit, or watchdog loss of this process/heartbeat. No model or
task configuration is changed, and the original keepalive file is untouched.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import pynvml

ROOT = Path('/cpfs01/pnx/power_agent')
ART = ROOT / 'artifacts'
STATE = ART / 'gpu_keepalive_yield_round155_20261016.json'
KEEPERS = [1824761, 1824763, 1824765, 1824767, 1824768, 1824771, 1824772, 1824775]
MODEL = set(range(3954772, 3954780))
SERVER = 3954486
QUEUES = [ART / ('tb21_queue_' + tag + '.json') for tag in [
    'qwen35_prefix_value_round127_20261016', 'qwen35_prefix_value_full_round128_20261016',
    'qwen35_prefix_native_baseline_round129_20261016', 'qwen35_context_contrast_pilot_round146_20261016',
    'qwen35_structured_action_pilot_round153_20261016']]


def resume():
    for pid in KEEPERS:
        try:
            os.kill(pid, signal.SIGCONT)
        except ProcessLookupError:
            pass


def live(pid):
    p = Path('/proc') / str(pid) / 'stat'
    return p.exists() and p.read_text().rsplit(')', 1)[1].split()[0] != 'Z'


def all_registered_local_trials_ended():
    rows = [row for path in QUEUES for row in json.loads(path.read_text())['rows'] if '127.0.0.1:18610' in row['endpoint']]
    return all(row['phase'] == 'driver_terminal' and not live(row.get('pid', -1)) for row in rows)


def main():
    if STATE.exists():
        previous = json.loads(STATE.read_text())
        command = Path('/proc') / str(previous['pid']) / 'cmdline'
        if command.exists() and Path(__file__).name in command.read_bytes().replace(b'\0', b' ').decode():
            raise RuntimeError('A keepalive-yield controller is already running; inspect that process rather than starting another')
    for pid in KEEPERS:
        p = Path('/proc') / str(pid)
        assert p.joinpath('cmdline').read_bytes().replace(b'\0', b' ').decode().strip() == 'python3 gpu_keepalive.py'
        assert str(p.joinpath('cwd').resolve()) == '/cpfs01/pnx'
    pynvml.nvmlInit()
    handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(8)]
    cursors = [0] * 8
    latest_model = {}
    started = datetime.now(timezone.utc).isoformat()
    state = dict(pid=os.getpid(), started_at=started, heartbeat=time.time(), phase='starting', keeper_pids=KEEPERS,
                 model_worker_pids=sorted(MODEL), model_server_pid=SERVER, queue_paths=[str(p) for p in QUEUES],
                 observation='NVML timestamped process-utilization samples; consume each sample once. Resume after3s without positive model activity or3s sustained low device activity.',
                 scope='Reversible scheduling of GPU keepalive only; resume whenever real work is insufficient or this controller ends. No source-file change, worker termination or model/task parameter change.')
    def save():
        state['heartbeat'] = time.time()
        state['at'] = datetime.now(timezone.utc).isoformat()
        temp = STATE.with_suffix('.tmp')
        temp.write_text(json.dumps(state, indent=2) + '\n')
        temp.replace(STATE)
    save()
    guard_source = f'''import json,os,signal,time
from pathlib import Path
pid={os.getpid()};state=Path({str(STATE)!r});keepers={KEEPERS!r}
while True:
 time.sleep(2)
 try:stale=time.time()-json.loads(state.read_text())['heartbeat']>12
 except (FileNotFoundError,ValueError):stale=True
 if not Path('/proc',str(pid)).exists() or stale:
  for worker in keepers:
   try:os.kill(worker,signal.SIGCONT)
   except ProcessLookupError:pass
  break
'''
    guard = subprocess.Popen(['/usr/bin/python3', '-c', guard_source], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    state['watchdog_pid'] = guard.pid
    paused = False
    resumed_at = time.time()
    last_model_activity = 0.
    low_device_since = None
    checks = 0
    def stop(*_):
        raise SystemExit()
    signal.signal(signal.SIGTERM, stop)
    try:
        while live(SERVER):
            checks += 1
            try:
                now = time.time()
                for i, handle in enumerate(handles):
                    try:
                        samples = pynvml.nvmlDeviceGetProcessUtilization(handle, cursors[i])
                    except pynvml.NVMLError_NotFound:
                        samples = []
                    if samples:
                        cursors[i] = max(s.timeStamp for s in samples)
                    for sample in samples:
                        if sample.pid in MODEL:
                            timestamp = sample.timeStamp / 1e6
                            latest_model[i] = (timestamp, sample.smUtil)
                            if sample.smUtil > 0:
                                last_model_activity = max(last_model_activity, timestamp)
                utils = [float(pynvml.nvmlDeviceGetUtilizationRates(h).gpu) for h in handles]
                mean_sm = sum(sm for timestamp, sm in latest_model.values() if now-timestamp <= 2.) / 8.
                if paused and min(utils) < 25.:
                    low_device_since = low_device_since or now
                else:
                    low_device_since = None
                if paused:
                    should_pause = now-last_model_activity < 3. and (low_device_since is None or now-low_device_since < 3.)
                else:
                    # A positive sample from BEFORE the last resume cannot
                    # immediately pause an idle keeper again.
                    should_pause = last_model_activity > resumed_at and now-last_model_activity < 2.
                if should_pause != paused:
                    if should_pause:
                        for pid in KEEPERS:
                            os.kill(pid, signal.SIGSTOP)
                    else:
                        resume()
                        resumed_at = now
                    paused = should_pause
                    print(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(), keepers_paused=paused,
                                          model_mean_SM=mean_sm, device_utils=utils)), flush=True)
                state.update(phase='keepers_yielded_to_inference' if paused else 'original_keepalive_running',
                             keepers_paused=paused, model_mean_SM=mean_sm, device_utils=utils, checks=checks,
                             newest_positive_model_sample_age_seconds=now-last_model_activity if last_model_activity else None)
                save()
                if checks % 15 == 0 and all_registered_local_trials_ended():
                    break
                time.sleep(1)
            except (subprocess.SubprocessError, OSError, pynvml.NVMLError) as error:
                resume()
                paused = False
                resumed_at = time.time()
                state.update(phase='keepers_restored_after_observation_error', error=str(error), keepers_paused=False)
                save()
                time.sleep(2)
    finally:
        resume()
        state.update(phase='ended_original_keepalive_restored', keepers_paused=False)
        save()


if __name__ == '__main__':
    main()
