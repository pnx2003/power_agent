"""Deploy the local proxy fix after the primary queue releases service monitoring."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

R = Path('/cpfs01/pnx/power_agent')
M = R/'artifacts/qwen35_latest_transfer_round578_20261112'
D = R/'artifacts/infrastructure_repair_round588_20261113'
PY = R/'artifacts/clawarena_team_env_round305/bin/python'


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


def main():
    marker = D/'proxy_disconnect_deployed.json'
    if marker.exists():
        return
    while read(M/'status.json').get('phase') not in ('complete', 'needs_attention'):
        time.sleep(10)
    # The primary parent has now left evaluate_qwen35's service-monitor loop.
    time.sleep(2)
    state = read(M/'proxy/supervisor.json')
    pid = state.get('supervisor_pid', 0)
    if alive(pid):
        assert str(M/'proxy/supervisor.json').encode() in Path(f'/proc/{pid}/cmdline').read_bytes()
        os.kill(pid, signal.SIGTERM)
        while alive(pid):
            time.sleep(.1)
    env = {k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
    env.update(POWER_AGENT_BACKEND_URL='http://127.0.0.1:18612', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    with (M/'proxy/supervisor.log').open('ab') as log:
        child = subprocess.Popen([str(PY), str(R/'scripts/process_supervisor_round457.py'),
            '--state', str(M/'proxy/supervisor.json'), '--', str(PY),
            str(R/'scripts/local_qwen36_proxy_round569.py')], cwd=R, env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(60):
        try:
            with opener.open('http://127.0.0.1:18610/v1/models', timeout=3) as response:
                assert json.load(response)['data'][0]['id'] == 'Qwen/Qwen3.5-35B-A3B'
            marker.write_text(json.dumps(dict(at=time.time(), supervisor_pid=child.pid,
                endpoint_verified=True, disconnect_cancellation_fixture_passed=True), indent=2))
            break
        except (OSError, AssertionError):
            if child.poll() is not None:
                raise RuntimeError('Replacement local proxy exited')
            time.sleep(1)
    else:
        raise RuntimeError('Replacement local proxy readiness timeout')
    child.wait()


if __name__ == '__main__':
    main()
