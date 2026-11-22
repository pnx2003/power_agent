"""Drain the admitted pairs and move their local Qwen server to all eight GPUs."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_grounded_repair_round73 import write

ROOT = Path('/cpfs01/pnx/power_agent')
TAG = 'qwen35_round90_20261014'
ARTIFACTS = ROOT / 'artifacts'
STATE = ARTIFACTS / ('qwen35_tp8_migration_' + TAG + '.json')
QUEUE = ARTIFACTS / ('tb21_full80k_queue_' + TAG + '.json')
MANIFEST = ARTIFACTS / ('tb21_full80k_manifest_' + TAG + '.json')
SERVER = ARTIFACTS / 'qwen35_local_server_round90_20261014.json'


def now():
    return datetime.now(timezone.utc).isoformat()


def server_load(port):
    return json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/get_load', timeout=5))


def stop_service(pid, required_command):
    command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    assert required_command in command
    if os.getpgid(pid) == pid:
        os.killpg(pid, signal.SIGTERM)
    else:
        os.kill(pid, signal.SIGTERM)
    for _ in range(100):
        if not process_live(pid):
            return dict(pid=pid, command=command, stopped_at=now())
        time.sleep(.1)
    raise RuntimeError(f'Service {pid} did not stop')


def start_background(command, log_name, env=None):
    log = ROOT / 'logs' / log_name
    with log.open('x') as stream:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    return dict(pid=proc.pid, command=command, log=str(log))


def main():
    assert not STATE.exists()
    queue = json.loads(QUEUE.read_text())
    workers = [r for r in queue['rows'] if r['phase'] == 'driver_started']
    assert all(r['stage'] == 'full89' for r in workers)
    assert len(workers) == 8
    assert all(process_live(r['pid']) for r in workers)
    coordinator_pid = queue['pid']
    command = Path(f'/proc/{coordinator_pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    assert 'scripts.tb21_qwen35_full80k_round90 --schedule' in command
    assert all(d['num_reqs'] == 0 and d['num_waiting_reqs'] == 0 for d in server_load(18600))
    assert all(d['num_reqs'] == 0 and d['num_waiting_reqs'] == 0 for d in server_load(18700))
    state = dict(pid=os.getpid(), phase='draining_current_pairs', started_at=now(),
        old_coordinator_pid=coordinator_pid, current_workers=workers,
        reply_cap=80000, per_arm_concurrency=4, running_actors_interrupted=False,
        target_GPUs=list(range(8)), target_TP=8, graded_trials_retried=0)
    write(STATE, state)
    os.kill(coordinator_pid, signal.SIGTERM)
    for _ in range(50):
        if not process_live(coordinator_pid):
            break
        time.sleep(.1)
    assert not process_live(coordinator_pid)
    queue = json.loads(QUEUE.read_text())
    queue['phase'] = 'draining_current_pairs_before_tp8'
    write(QUEUE, queue)
    state['retired_idle_services'] = [
        stop_service(278739, '--served-model-name Agent-RRM'),
        stop_service(820327, 'scripts.serve_frozen_initial_head_potential'),
        stop_service(2429645, '--served-model-name Qwen/Qwen3.6-35B-A3B')]
    write(STATE, state)
    while any(process_live(r['pid']) for r in workers):
        state.update(checked_at=now(), live_workers=[r['pid'] for r in workers if process_live(r['pid'])])
        write(STATE, state)
        time.sleep(10)
    assert all(Path(r['outcome']).exists() and json.loads(Path(r['outcome']).read_text())['phase'] == 'terminal'
               for r in workers)
    assert all(d['num_reqs'] == 0 and d['num_waiting_reqs'] == 0 for d in server_load(18610))
    old_server = json.loads(SERVER.read_text())
    state['retired_tp2_server'] = stop_service(old_server['pid'], '--tp-size 2')
    state.update(phase='starting_tp8_server', drained_at=now())
    write(STATE, state)
    SERVER.with_name('qwen35_local_server_round90_20261014.before_tp8.json').write_bytes(SERVER.read_bytes())
    command = list(old_server['command'])
    command[command.index('--tp-size') + 1] = '8'
    env = os.environ.copy()
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7', SGLANG_RETURN_ORIGINAL_LOGPROB='0',
        SGLANG_DISABLE_CUDNN_CHECK='1', PYTHONUNBUFFERED='1',
        PYTHONPATH=str(ROOT / 'scripts/qwen35_sglang_compat'))
    launched = start_background(command, 'qwen35_local_tp8_round90_20261014.log', env)
    new_server = dict(old_server, **launched, TP=8, gpus=list(range(8)))
    write(SERVER, new_server)
    state['new_server'] = new_server
    write(STATE, state)
    for _ in range(180):
        if not process_live(launched['pid']):
            raise RuntimeError('TP8 server exited; inspect its startup log')
        try:
            info = json.load(urllib.request.urlopen('http://127.0.0.1:18610/get_server_info', timeout=5))
            health = urllib.request.urlopen('http://127.0.0.1:18610/health', timeout=5).status
            if health == 200 and info['tp_size'] == 8:
                break
        except (OSError, ValueError):
            pass
        time.sleep(5)
    else:
        raise RuntimeError('TP8 server startup did not finish')
    probe_path = ARTIFACTS / ('full_action_native_tp8_' + TAG + '.json')
    probe_command = ['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python',
        'scripts/verify_full_action_semantic_round84.py', '--api', 'http://127.0.0.1:18610/v1',
        '--model', 'Qwen/Qwen3.5-35B-A3B', '--tokenizer-path', '/cpfs01/models/Qwen/Qwen3.5-35B-A3B',
        '--request-timeout', '600', '--output', str(probe_path)]
    state.update(phase='checking_tp8_native_protocol',
        native_probe=start_background(probe_command, 'full80k_qwen35_tp8_native_round91_20261014.log'))
    write(STATE, state)
    while process_live(state['native_probe']['pid']):
        time.sleep(5)
    assert json.loads(probe_path.read_text())['passed']
    canonical_proof = ARTIFACTS / ('full_action_native_' + TAG + '.json')
    canonical_proof.with_name('full_action_native_tp2_' + TAG + '.json').write_bytes(canonical_proof.read_bytes())
    canonical_proof.write_bytes(probe_path.read_bytes())
    manifest = json.loads(MANIFEST.read_text())
    MANIFEST.with_name('tb21_full80k_manifest_' + TAG + '.before_tp8.json').write_bytes(MANIFEST.read_bytes())
    manifest.update(local_TP=8, local_GPUs=list(range(8)), hardware_migration=dict(
        at=now(), previous_TP=2, previous_GPUs=[6,7],
        completed_under_TP2=[dict(task=r['task'], arm=r['arm'], name=r['name']) for r in workers],
        remaining_trials_use_TP8=True, endpoint_unchanged=True, actor_configuration_unchanged=True,
        same_hardware_within_each_task_pair=True, native_proof=str(probe_path)))
    write(MANIFEST, manifest)
    resumed = start_background(['python', '-m', 'scripts.tb21_qwen35_full80k_round90', '--resume'],
        'full80k_qwen35_tp8_coordinator_round91_20261014.log')
    state.update(phase='tp8_running', completed_at=now(), resumed_coordinator=resumed)
    write(STATE, state)
    print(json.dumps(dict(phase=state['phase'], TP=8, GPUs=list(range(8)), coordinator_pid=resumed['pid'])), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        if STATE.exists():
            state = json.loads(STATE.read_text())
            state.update(phase='migration_error', error=type(error).__name__ + ': ' + str(error), at=now())
            write(STATE, state)
        raise
