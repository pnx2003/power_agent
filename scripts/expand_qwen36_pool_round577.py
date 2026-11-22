"""Drain current AutomationBench calls and enable hot updates to remote hosts."""
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

R = Path('/cpfs01/pnx/power_agent')
BASE = R/'artifacts/qwen36_remote_pool_round576_20261112'
OLD = BASE/'native_pool'
NEW = BASE/'native_pool4'
PY = R/'artifacts/clawarena_team_env_round305/bin/python'
SLOTS = R/'artifacts/qwen36_automation_tuning_round567_20261110/request_slots'
HOSTS = ['109.22.128.162', '109.22.128.149', '109.22.128.150', '109.22.128.159']


def state(phase, **extra):
    value = dict(at=time.time(), phase=phase, hosts=HOSTS, **extra)
    tmp = NEW/'expansion.tmp'
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(NEW/'expansion.json')


def hold(index):
    handle = (SLOTS/str(index)).open('a')
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle


def main():
    NEW.mkdir(parents=True, exist_ok=True)
    (NEW/'hosts.json').write_text(json.dumps(dict(hosts=HOSTS), indent=2))
    state('finishing_current_calls')
    handles = []
    child = None
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            handles = list(pool.map(hold, range(6)))
        previous = json.loads((OLD/'status.json').read_text())
        if any(previous.get('active', {}).values()):
            raise RuntimeError('Unexpected calls outside AutomationBench admission slots')
        (NEW/'status.json').write_text(json.dumps(previous, indent=2))
        owner = json.loads((OLD/'supervisor.json').read_text())['child_pid']
        command = Path(f'/proc/{owner}/cmdline').read_bytes()
        if b'qwen36_remote_pool_round576.py' not in command:
            raise RuntimeError('Pool process changed')
        state('replacing_idle_pool')
        os.kill(owner, signal.SIGTERM)
        while True:
            with socket.socket() as connection:
                if connection.connect_ex(('127.0.0.1', 18615)) != 0:
                    break
            time.sleep(.1)
        env = {k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
        env.update(QWEN36_POOL_ENDPOINT='http://127.0.0.1:18615', QWEN36_POOL_ASSIGN='0',
                   QWEN36_POOL_DIRECTORY=str(NEW))
        with (NEW/'pool.log').open('ab') as log:
            child = subprocess.Popen([str(PY), str(R/'scripts/qwen36_remote_pool_round576.py')],
                cwd=R, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        for _ in range(300):
            if child.poll() is not None:
                raise RuntimeError('Expanded pool exited')
            with socket.socket() as connection:
                if connection.connect_ex(('127.0.0.1', 18615)) == 0:
                    break
            time.sleep(.1)
        else:
            raise RuntimeError('Expanded pool did not listen')
        current = json.loads((BASE/'current.json').read_text())
        current.update(at=time.time(), status=str(NEW/'status.json'), remote_hosts=HOSTS,
                       supervisor_state=str(NEW/'supervisor.json'))
        (BASE/'current.json').write_text(json.dumps(current, indent=2))
        state('running', pool_pid=child.pid, model_parameters_unchanged=True)
    finally:
        for handle in handles:
            handle.close()
    if child is not None:
        raise SystemExit(child.wait())


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        state('needs_attention', error=str(error))
        raise
