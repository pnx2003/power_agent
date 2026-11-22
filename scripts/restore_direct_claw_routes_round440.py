"""Drain misrouted gateways and replace listeners on their assigned live hosts."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.queue_skills_tuning_round416 import read, write, environment
from scripts.shared_endpoint_actor_reservations import process_live

RUN = ROOT / 'artifacts/direct_claw_routes_round440_20261031'


def main():
    RUN.mkdir(exist_ok=True)
    prior = read(RUN / 'handoff.json').get('jobs', [])
    state = read(ROOT / 'artifacts/eight_node_round428_20261030/status.json')
    catalog = read(ROOT / 'artifacts/eight_node_round428_20261030/registration.json')
    jobs = {j['id']: j for j in catalog['jobs']}
    route_path = ROOT / 'artifacts/temporary_qwen_round415_20261029/routing.json'
    route = read(route_path)
    route['revived_hosts'] = ['109.22.128.147', '109.22.128.168']
    route['revived_at_round440'] = time.time()
    write(route_path, route)
    processes = []
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv = [os.fsdecode(x) for x in path.read_bytes().split(b'\0') if x]
            stat = path.with_name('stat').read_text().rsplit(')', 1)[1].split()
            if len(argv) > 2 and argv[1] == '-c':
                processes.append((int(path.parent.name), int(stat[1]), argv))
        except (OSError, UnicodeError):
            continue
    import httpx
    for name, active in state['active'].items():
        if active['benchmark'] != 'clawarena' or active['role'] not in ['147', '168']:
            continue
        if any(row['id'] == name and process_live(row['replacement_pid']) for row in prior):
            continue
        for pid, parent, argv in processes:
            if parent != active['pid'] or not process_live(pid):
                continue
            env = dict(x.split('=', 1) for x in (Path('/proc') / str(pid) / 'environ')
                       .read_bytes().decode().split('\0') if '=' in x)
            if env.get('QWEN36_PRIMARY_BACKEND') == active['endpoint']:
                continue
            port = int(env['RESEARCH_GATEWAY_PORT'])
            old_backend = env.get('QWEN36_PRIMARY_BACKEND')
            for key in list(env):
                if key.lower() in ['http_proxy', 'https_proxy', 'all_proxy']:
                    env.pop(key)
            env.update(QWEN36_PRIMARY_BACKEND=active['endpoint'], QWEN36_BACKENDS=active['endpoint'],
                SKILLSBENCH_BACKEND_ALLOWLIST=active['endpoint'],
                SKILLSBENCH_CONCURRENCY_PER_BACKEND='12',
                ROUND440_GATEWAY_SOURCE=str(Path(jobs[name]['campaign']) / 'gateway_source'))
            # Uvicorn closes its listener on SIGTERM, then drains accepted calls.
            # The native scenario processes and their in-flight model requests stay alive.
            os.kill(pid, signal.SIGTERM)
            time.sleep(.5)
            with (RUN / (name + '.log')).open('a') as log:
                replacement = subprocess.Popen([argv[0], '-u', str(ROOT / 'scripts/rehydrated_gateway_round440.py')],
                    cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
            row = dict(id=name, at=time.time(), original_pid=pid, replacement_pid=replacement.pid,
                old_backend=old_backend, new_backend=active['endpoint'], port=port,
                native_scenario_processes_retained=True, history_replayed_from_public_tool_cycles=True)
            with httpx.Client(trust_env=False, timeout=3) as client:
                for _ in range(45):
                    if replacement.poll() is not None:
                        raise RuntimeError('Replacement gateway exited: ' + str(RUN / (name + '.log')))
                    try:
                        health = client.get(f'http://127.0.0.1:{port}/health').json()
                        if health.get('backends') == [active['endpoint']]:
                            row['verified_ready'] = True
                            break
                    except (httpx.HTTPError, ValueError):
                        pass
                    time.sleep(1)
                else:
                    raise RuntimeError('Replacement did not become ready; inspect ' + name)
            prior.append(row)
            write(RUN / 'handoff.json', dict(at=time.time(), jobs=prior))
            print('DIRECT', name, old_backend, '->', active['endpoint'], replacement.pid, flush=True)
            break
    print(json.dumps(dict(replaced=len(prior), verified=sum(x.get('verified_ready', False) for x in prior))))


if __name__ == '__main__':
    main()
