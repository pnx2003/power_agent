"""Full audio coverage plus registered TB seed pairs on the two temporary hosts."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.queue_skills_tuning_round416 import read, write, environment, model_state
from scripts import queue_main_ablation_round404 as old
from scripts.shared_endpoint_actor_reservations import process_live

RUN = ROOT / 'artifacts/mixed_audio_round422_20261030'
PILOT = ROOT / 'artifacts/gemma_audio_round421_20261030/campaign'
PYTHON = ROOT / 'artifacts/clawarena_team_env_round305/bin/python'


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (RUN / 'registration.json').exists():
            return read(RUN / 'registration.json')
        data = ROOT / 'third_party/ClawArena/ClawArena-Team/data/clawarena-team/scenarios'
        audio = sorted(s.name for s in data.iterdir() if s.is_dir() and
                       any(p.suffix.lower() in {'.wav', '.mp3', '.flac', '.m4a', '.ogg'}
                           for p in (s / 'workspace').rglob('*')))
        remaining = [s for s in audio if s != 's_ab_test_postmortem']
        roles = {}
        for index, role in enumerate(['147', '168']):
            campaign = RUN / role / 'audio_campaign'
            campaign.mkdir(parents=True, exist_ok=True)
            # Keep all sampling code, prompts, tools, budgets and scorers frozen.
            for name in ['gateway_source', 'terminal_source']:
                shutil.copytree(PILOT / name, campaign / name, symlinks=True,
                                ignore=shutil.ignore_patterns('__pycache__'))
            for name in ['inventory.json', 'assets']:
                (campaign / name).symlink_to(PILOT / name)
            shutil.copytree(PILOT / 'claw_template', campaign / 'claw_template')
            plan = read(PILOT / 'plan.json')
            plan['tasks']['clawarena'] = remaining
            write(campaign / 'plan.json', plan)
            write(campaign / 'endpoint_capacity.json', {'endpoint_caps': {
                '127.0.0.1:18600': 12, '109.22.128.147:18600': 12, '109.22.128.168:18600': 12}})
            policy = 'fixed_base' if role == '147' else 'ablate_error_types'
            tb_policy = 'main_tb404' if role == '147' else 'fixed_base'
            tb = next(j for j in old.prepare()['jobs'] if j['benchmark'] == 'terminalbench'
                      and j['policy'] == tb_policy and j['seed'] == 777)
            roles[role] = {'campaign': str(campaign), 'audio_policy': policy,
                           'gateway_port': 25600 + index, 'tb_job': tb}
        registration = {'at': time.time(), 'audio_scenarios': audio,
                        'remaining_audio_scenarios': remaining,
                        'pilot_results_retained_at': str(PILOT), 'total_scenarios_per_arm': len(audio),
                        'audio_specialist': 'google/gemma-4-E2B-it',
                        'comparison': 'Same Gemma pool in both arms; natural official subagent selection, no forced delegation.',
                        'historical_19_scenarios_unchanged': True,
                        'physical_request_cap_per_host': 12, 'roles': roles}
        write(RUN / 'registration.json', registration)
        return registration


def run(role):
    registration = prepare()
    directory = RUN / role
    lane = registration['roles'][role]
    # Stable aliases bypass the old retired-IP rewrite and prefer the live remote.
    endpoint = 'http://127.0.0.1:' + ('18647' if role == '147' else '18668')
    with (directory / 'queue.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        state = read(directory / 'status.json')
        active = {k: v for k, v in state.get('active', {}).items() if process_live(v)}
        attempts = state.get('attempts', {})
        while True:
            active = {k: v for k, v in active.items() if process_live(v)}
            audio_folder = Path(lane['campaign']) / 'jobs' / f'clawarena_{lane["audio_policy"]}_s111'
            audio_result = read(audio_folder / 'terminal.json')
            complete = {'audio': audio_result.get('phase') == 'finished' and
                        audio_result.get('completed_units', 0) == len(registration['remaining_audio_scenarios']),
                        'terminalbench': old.complete(lane['tb_job'])}
            if model_state(endpoint).get('ready'):
                for kind in ['audio', 'terminalbench']:
                    from power_agent.experiment_priority_round428 import seed_admitted
                    if kind == 'terminalbench' and not seed_admitted():
                        continue
                    if complete[kind] or kind in active or attempts.get(kind, 0) >= 2:
                        continue
                    folder = audio_folder if kind == 'audio' else old.folder(lane['tb_job'])
                    folder.mkdir(parents=True, exist_ok=True)
                    with (folder / 'coordinator.lock').open('a') as joblock:
                        try:
                            fcntl.flock(joblock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                    if kind == 'audio':
                        command = [str(PYTHON), '-u', str(ROOT / 'scripts/run_qwen36_progress_round378.py'),
                                   '--model', 'Qwen/Qwen3.5-35B-A3B', '--run-dir', lane['campaign'],
                                   '--benchmark', 'clawarena', '--policy', lane['audio_policy'], '--seed', '111',
                                   '--endpoints', endpoint, '--concurrency', '2', '--per-endpoint-cap', '12',
                                   '--gateway-port', str(lane['gateway_port'])]
                    else:
                        command = old.command(lane['tb_job'], endpoint)
                        command[command.index('--concurrency') + 1] = '6'
                    env = environment()
                    env.update(AGENTBAY_KEY_IDS='9a2e2d,94825e,f16e72,600b0c,580916,798cc7',
                               AGENTBAY_KEY_SOFT_CAP='64', GOMAXPROCS='2', TOKIO_WORKER_THREADS='1')
                    with (directory / (kind + '.log')).open('a') as log:
                        child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                                 stdout=log, stderr=log, start_new_session=True)
                    active[kind] = child.pid
                    attempts[kind] = attempts.get(kind, 0) + 1
            finished = all(complete.values())
            write(directory / 'status.json', {'at': time.time(), 'pid': os.getpid(), 'role': role,
                  'phase': 'finished' if finished else 'running', 'active': active,
                  'attempts': attempts, 'complete': complete, 'endpoint': endpoint,
                  'audio_completed': audio_result.get('completed_units', 0),
                  'audio_planned': len(registration['remaining_audio_scenarios']),
                  'tb_valid': read(old.folder(lane['tb_job']) / 'terminal_scores.json').get('valid', 0),
                  'physical_request_cap': 12})
            if finished:
                return
            time.sleep(20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', choices=['147', '168'])
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare(), ensure_ascii=False))
    else:
        run(args.role)
