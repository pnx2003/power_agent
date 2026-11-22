"""User-authorized main-only timeout reruns and a Qwen3.6 Claw handoff."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts.queue_skills_tuning_round416 import environment, read, write
from scripts.shared_endpoint_actor_reservations import process_live

RUN = ROOT / 'artifacts/main_timeout_recovery_round451_20261031'
Q36 = ROOT / 'artifacts/qwen36_tb21_main_round443_20261031'
Q35 = ROOT / 'artifacts/progress_exploration_round355_20261025/jobs/38_typed_adaptive_stall_s111'
PY = str(ROOT / 'artifacts/clawarena_team_env_round305/bin/python')
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
KEYS = '9a2e2d,94825e,f16e72,600b0c,580916,798cc7'


def launch(command, log):
    env = environment()
    env.update(AGENTBAY_KEY_IDS=KEYS, AGENTBAY_KEY_SOFT_CAP='64', TOKIO_WORKER_THREADS='2')
    with log.open('a') as stream:
        return subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=stream, start_new_session=True).pid


def snapshot(original, target):
    if target.exists():
        return
    shutil.copytree(original, target, symlinks=True, ignore=shutil.ignore_patterns('__pycache__', '*.log'))
    for filename in ['agentbay_key_pool_round395.py', 'tb21_cached_image_round396.py', 'tb21_cache_transport_round448.py']:
        shutil.copy2(ROOT / 'power_agent' / filename, target / 'power_agent' / filename)
    entry = target / 'scripts/terminal_trial_entry_round335.py'
    text = entry.read_text()
    if '_pool404()' not in text:
        text = text.replace('from power_agent.publication_trace_round186 import',
            'from power_agent.agentbay_key_pool_round395 import install as _pool404\n_pool404()\n'
            'from power_agent.publication_trace_round186 import')
        entry.write_text(text)


def prepare_claw():
    campaign = RUN / 'qwen36_claw'
    if (campaign / 'plan.json').exists():
        return
    original = ROOT / 'artifacts/completion_rebalance_round433_20261031/audio_campaign'
    campaign.mkdir(parents=True, exist_ok=True)
    for kind in ['gateway_source', 'terminal_source']:
        shutil.copytree(original / kind, campaign / kind, symlinks=True,
            ignore=shutil.ignore_patterns('__pycache__', '*.log'))
        for package in ['scripts', 'power_agent']:
            for path in (campaign / kind / package).glob('*.py'):
                text = path.read_text().replace('Qwen3.5-35B-A3B', 'Qwen3.6-35B-A3B')
                text = text.replace('/cpfs01/models/Qwen/Qwen3.6-35B-A3B',
                                    '/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B')
                path.write_text(text)
    shutil.copytree(original / 'claw_template', campaign / 'claw_template')
    for path in (campaign / 'claw_template').rglob('*'):
        if path.is_file():
            path.write_text(path.read_text().replace('Qwen3.5-35B-A3B', 'Qwen3.6-35B-A3B'))
    for name in ['assets', 'inventory.json']:
        (campaign / name).symlink_to((original / name).resolve())
    # Existing plans bypass generic preparation; preserve the current audio
    # specialist and frozen task/main-method implementation.
    plan = copy.deepcopy(read(original / 'plan.json'))
    nonaudio = read(ROOT / 'artifacts/main_ablation_round404_20261027/local/campaign/plan.json')['tasks']['clawarena']
    plan.update(model='Qwen/Qwen3.6-35B-A3B',
        model_path='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B', method='main_claw404', controls=[])
    plan['tasks']['clawarena'] = list(nonaudio) + plan['tasks']['clawarena']
    write(campaign / 'transport_ready_round404.json', dict(infrastructure_only=True))
    write(campaign / 'plan.json', plan)


def prepare():
    if (RUN / 'registration.json').exists():
        return read(RUN / 'registration.json')
    RUN.mkdir(parents=True, exist_ok=True)
    selection = read(ROOT / 'artifacts/tb_timeout_audit_round450_20261031/rerun_selection.json')
    jobs = {}
    coverage = read(ROOT / 'artifacts/tb_image_probe_round396.json')['coverage']['covered']
    for model, folder in [('qwen3.5', Q35), ('qwen3.6', Q36 / 'jobs/terminalbench_main_tb404_s111')]:
        original = read(folder / 'terminal_manifest.json')['job']
        source = RUN / model / 'terminal_source'
        snapshot(Path(original['source_snapshot']), source)
        selected = [r for r in selection['records'] if r['model'] == model and r['selected']]
        job = copy.deepcopy(original)
        job.update(id=f'terminalbench_main_timeout_recovery_{model}_s111',
            tasks=sorted(r['task'] for r in selected), source_snapshot=str(source),
            attempt_limit=2, unstarted_attempt_offsets={}, live_trial_limit=24 if model=='qwen3.6' else 16,
            per_backend_live_trial_limit=12 if model=='qwen3.6' else 2,
            native_request_slot_admission=True, preloaded_image_tasks=sorted(coverage), cache_transport_round448=True)
        endpoints = (['http://109.22.128.164:8000', 'http://109.22.128.141:8000'] if model=='qwen3.6' else
            ['http://127.0.0.1:18600'] + ['http://109.22.128.'+ip+':18600' for ip in ['147','168','169','153','155','140','154']])
        jobs[model] = dict(job=job, endpoints=endpoints, original_folder=str(folder), selected=selected)
        write(RUN / model / 'job.json', job)
    prepare_claw()
    registration = dict(at=time.time(), jobs=jobs, seed=111,
        selection='Failed main-method sampler timeout with a pending model request or completed response >=120s, frozen before rerun; explicit user authorization.',
        reporting='Keep original full-run score and separate first-valid rerun result. This failure-selected diagnostic rerun is not an independent full benchmark.',
        deadlines='Original task agent/verifier timeouts, internal reserve and reply/context limits retained.',
        baselines_and_ablations_restarted=False, physical_cap_per_host=12,
        qwen36_claw=dict(policy='main_claw404', seed=111, scenarios=40, audio_scenarios=21,
            gate='Original Qwen3.6 TB89 valid and timeout recovery finished before Claw starts', concurrency=24))
    write(RUN / 'registration.json', registration)
    return registration


def ready(endpoint, model):
    try:
        with OPENER.open(endpoint + '/health', timeout=4) as response:
            if response.status != 200:
                return False
        with OPENER.open(endpoint + '/model_info', timeout=4) as response:
            info = json.load(response)
        return Path(info['model_path']).name == ('Qwen3.6-35B-A3B' if model=='qwen3.6' else 'Qwen3.5-35B-A3B')
    except (OSError, ValueError, KeyError):
        return False


def run_tb(model):
    reg = prepare()['jobs'][model]
    folder = RUN / model / 'job'
    from scripts import run_terminal_research_round335 as runner
    import power_agent.experiment_priority_round376 as priority
    priority.defer = lambda *args, **kwargs: False
    runner.ready_states = lambda: read(RUN / model / 'ready.json').get('endpoints', [])
    env = environment()
    env.update(RESEARCH_BACKGROUND_JOB='1', AGENTBAY_KEY_IDS=KEYS, AGENTBAY_KEY_SOFT_CAP='64')
    with (RUN / model / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(RUN / model / 'controller.json', dict(pid=os.getpid(), at=time.time()))
        result = runner.run_job(folder, reg['job'], env, {})
        write(RUN / model / 'terminal.json', result)


def report(model, reg):
    scores = read(RUN / model / 'job/terminal_scores.json') if (RUN / model / 'job/terminal_scores.json').exists() else {}
    original = read(Path(reg['original_folder']) / 'terminal_scores.json')
    selected = scores.get('scores', {})
    write(RUN / model / 'comparison.json', dict(at=time.time(),
        original_full=dict(valid=original['valid'], passed=original['passed'], planned=89),
        rerun=dict(valid=len(selected), planned=len(reg['job']['tasks']), passed=sum(v==1 for v in selected.values()), scores=selected),
        selection=reg.get('selection', prepare()['selection']), original_scores_preserved=True,
        note='Failure-selected diagnostic reruns are reported separately; no best-of merge or claim of independent full-run improvement.'))
    return len(selected) == len(reg['job']['tasks'])


def refresh_qwen36_review(reg, state):
    original = read(Q36 / 'jobs/terminalbench_main_tb404_s111/terminal_scores.json')
    path = ROOT / 'artifacts/qwen36_congestion_review_round452_20261031/review.json'
    review = read(path)
    if review['original_valid'] < original['valid']:
        if not process_live(state.get('review_pid')):
            state['review_pid'] = launch([PY, '-u', str(ROOT / 'scripts/audit_qwen36_congestion_round452.py')],
                RUN / 'congestion_review.log')
        return reg, False
    spec = reg['jobs']['qwen3.6']
    additions = sorted({r['task'] for r in review['records'] if r['selected']} - set(spec['job']['tasks']))
    if additions:
        spec['job']['tasks'] = sorted(set(spec['job']['tasks']) | set(additions))
        spec['target_generation'] = spec.get('target_generation', 1) + 1
        spec.setdefault('review_updates', []).append(dict(at=time.time(), original_valid=original['valid'], added=additions))
        for row in review['records']:
            if row['task'] in additions:
                spec['selected'].append(dict(row, original_reward=0))
        write(RUN / 'registration.json', reg)
        write(RUN / 'qwen3.6/job.json', spec['job'])
    return reg, True


def main():
    reg = prepare()
    with (RUN / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = read(RUN / 'status.json') if (RUN / 'status.json').exists() else dict(tb={})
        while True:
            reg = read(RUN / 'registration.json')
            reg, review_current = refresh_qwen36_review(reg, state)
            for model, spec in reg['jobs'].items():
                live = [e for e in spec['endpoints'] if ready(e, model)]
                write(RUN / model / 'ready.json', dict(at=time.time(), endpoints=live))
                complete = report(model, spec)
                row = state['tb'].setdefault(model, dict(starts=0))
                row['complete'] = complete
                generation = spec.get('target_generation', 1)
                if row.get('generation', 1) != generation and process_live(row.get('pid')):
                    # Only the coordinator is replaced. Detached official actors
                    # and all first-valid rerun results are adopted by run_job.
                    proc = Path('/proc/' + str(row['pid']))
                    command = (proc / 'cmdline').read_bytes()
                    if b'--run-tb' not in command or model.encode() not in command:
                        raise RuntimeError('Unexpected recovery coordinator during target expansion')
                    os.kill(row['pid'], signal.SIGTERM)
                    for _ in range(40):
                        if not process_live(row['pid']):
                            break
                        time.sleep(.05)
                if complete or process_live(row.get('pid')) or not live:
                    continue
                if row['starts'] and row.get('generation', 1) == generation:
                    row['phase'] = 'needs_attention'
                    continue
                row.update(pid=launch([PY, '-u', __file__, '--run-tb', model], RUN / model / 'controller.log'),
                    starts=row['starts']+1, generation=generation, phase='running')
            original = read(Q36 / 'jobs/terminalbench_main_tb404_s111/terminal_scores.json')
            if original['valid'] == 89 and review_current and state['tb']['qwen3.6']['complete']:
                claw = state.setdefault('claw', dict(starts=0))
                if not claw['starts']:
                    command = [PY, '-u', str(ROOT / 'scripts/run_main_ablation_round404.py'),
                        '--model', 'Qwen/Qwen3.6-35B-A3B', '--run-dir', str(RUN / 'qwen36_claw'),
                        '--benchmark', 'clawarena', '--policy', 'main_claw404', '--seed', '111',
                        '--endpoints', ','.join(reg['jobs']['qwen3.6']['endpoints']),
                        '--concurrency', '24', '--per-endpoint-cap', '12', '--gateway-port', '29651']
                    claw.update(pid=launch(command, RUN / 'qwen36_claw/coordinator.log'), starts=1, phase='running')
            else:
                state['claw'] = dict(phase='waiting_for_tb_completion', original_tb_valid=original['valid'],
                                    original_tb_planned=89, timeout_recovery_complete=state['tb']['qwen3.6']['complete'])
            state.update(at=time.time(), pid=os.getpid(), phase='running')
            write(RUN / 'status.json', state)
            time.sleep(15)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-tb', choices=['qwen3.5', 'qwen3.6'])
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        reg = prepare()
        print(json.dumps(dict(tasks={k:len(v['job']['tasks']) for k,v in reg['jobs'].items()}, claw=reg['qwen36_claw'])))
    elif args.run_tb:
        run_tb(args.run_tb)
    else:
        main()
