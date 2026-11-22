"""Recover local serving when inference workers die behind a live HTTP frontend."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request
import fcntl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.queue_skills_tuning_round416 import read, write, environment
from scripts.shared_endpoint_actor_reservations import process_live

RUN = ROOT / 'artifacts/ten_node_utilization_round447_20261031'
OLD = ROOT / 'artifacts/automationbench_phase_precision_round444_20261031/local_server_recovery.json'
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def launch(command):
    env = environment()
    env.update(CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7', SGLANG_RETURN_ORIGINAL_LOGPROB='0',
        SGLANG_DISABLE_CUDNN_CHECK='1', SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK='0',
        TOKIO_WORKER_THREADS='2', PYTHONUNBUFFERED='1',
        PYTHONPATH=str(ROOT / 'scripts/qwen35_sglang_compat'))
    with (RUN / 'local_server.log').open('a') as log:
        return subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=log, start_new_session=True)


def stop(pid):
    if not process_live(pid):
        return
    args = (Path('/proc') / str(pid) / 'cmdline').read_bytes()
    assert b'/usr/local/bin/sglang' in args and b'18600' in args
    assert os.getpgid(pid) == pid
    os.killpg(pid, signal.SIGTERM)
    for _ in range(40):
        if not process_live(pid):
            return
        time.sleep(.1)
    os.killpg(pid, signal.SIGKILL)


def main():
    RUN.mkdir(exist_ok=True)
    with (RUN / 'local_server.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = read(OLD)
        previous = read(RUN / 'local_server_status.json')
        class Adopted:
            def __init__(self, pid):
                self.pid = pid
            def poll(self):
                return None if process_live(self.pid) else 0
        if process_live(previous.get('serving_pid')):
            child = Adopted(previous['serving_pid'])
        else:
            stop(old['pid'])
            child = None
        launched = time.time()
        failures = 0
        while True:
            if child is None or child.poll() is not None:
                try:
                    child = launch(old['command'])
                except BlockingIOError:
                    time.sleep(10)
                    continue
                launched = time.time()
            try:
                with OPENER.open('http://127.0.0.1:18600/health', timeout=5) as response:
                    healthy = response.status == 200
            except OSError:
                healthy = False
            failures = 0 if healthy else failures + 1
            write(RUN / 'local_server_status.json', dict(at=time.time(), supervisor_pid=os.getpid(),
                serving_pid=child.pid, healthy=healthy, consecutive_failed_checks=failures,
                warming_up=not healthy and time.time() - launched < 300))
            if not healthy and failures >= 3 and time.time() - launched >= 300:
                stop(child.pid)
                child = None
                failures = 0
            time.sleep(20)


if __name__ == '__main__':
    main()
