"""A fresh full89 seed, admitted after the existing full89 run releases TP8."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts import tb21_full80k_round84 as coordinator
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_grounded_repair_round73 import write

TAG = 'qwen35_round95_seed2_20261014'
OLD_TAG = 'qwen35_round90_20261014'
SEED = 2026106102
QUAL_SEED = 2026109500
API = 'http://127.0.0.1:18610/v1'
SOURCE = ROOT / 'artifacts' / ('tb21_full80k_source_' + TAG)
MANIFEST = ROOT / 'artifacts' / ('tb21_full80k_manifest_' + TAG + '.json')
QUEUE = ROOT / 'artifacts' / ('tb21_full80k_queue_' + TAG + '.json')
ANALYSIS = ROOT / 'artifacts' / ('tb21_full80k_analysis_' + TAG + '.json')
NATIVE_PROOF = ROOT / 'artifacts' / ('full_action_native_' + TAG + '.json')
WAIT = ROOT / 'artifacts' / ('full80k_admission_' + TAG + '.json')
PREVIOUS_QUEUE = ROOT / 'artifacts' / ('tb21_full80k_queue_' + OLD_TAG + '.json')
PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
CORE_FILES = ['power_agent/full_action_semantic_sampling_round84.py',
              'power_agent/semantic_repair_sampling_round77.py',
              'power_agent/tb21_completion_aware_round68.py']

coordinator.TAG = TAG
coordinator.SOURCE = SOURCE
coordinator.MANIFEST = MANIFEST
coordinator.STATE = QUEUE
coordinator.REPORT = ANALYSIS
coordinator.API = API
coordinator.NATIVE_PROOF = NATIVE_PROOF
coordinator.WORKER_SCRIPT = SOURCE / 'scripts/tb21_qwen35_second_seed_round95.py'
from scripts.refill_zero_call_images_round98 import recover
coordinator.RECOVERY_HOOK = lambda manifest, rows: recover(coordinator, manifest, rows)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    previous = json.loads((ROOT / 'artifacts' / ('tb21_full80k_manifest_' + OLD_TAG + '.json')).read_text())
    old_source = Path(previous['source_snapshot'])
    shutil.copytree(old_source, SOURCE, ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['tb21_qwen35_second_seed_round95.py', 'tb21_full80k_round84.py']:
        shutil.copyfile(ROOT / 'scripts' / name, SOURCE / 'scripts' / name)
    native = (ROOT / 'scripts/verify_full_action_semantic_round84.py').read_text()
    native = native.replace("sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']",
                           f"sys.path[:0] = [{str(SOURCE)!r}, str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']")
    native = native.replace("ROOT/'artifacts/verified_public_recovery_memory_round77_20261013.json'",
                           f"Path({str(SOURCE / 'repair_memory.json')!r})")
    native = native.replace('2026108400', str(QUAL_SEED)).replace('2026108401', str(QUAL_SEED + 1))
    (SOURCE / 'scripts/verify_full_action_semantic_round84.py').write_text(native)
    configs = ROOT / 'artifacts' / ('tb21_full80k_configs_' + TAG)
    configs.mkdir()
    trials = ROOT / 'artifacts' / ('tb21_full80k_trials_' + TAG)
    rows, readbacks = [], []
    from harbor.models.trial.config import TrialConfig
    for old in previous['rows']:
        seed = SEED if old['stage'] == 'full89' else QUAL_SEED
        name = f"tb21-{old['arm']}-{old['task']}-local-seed{seed}-{TAG}"
        config = json.loads(Path(old['configuration']).read_text())
        config.update(trial_name=name, trials_dir=str(trials))
        config['agent']['concurrency_group'] = name
        kwargs = config['agent']['kwargs']
        kwargs.update(sampling_seed=seed, repair_index_path=str(SOURCE / 'repair_memory.json'),
                      experience_index_path=str(SOURCE / 'compiled_training_experience.json'))
        TrialConfig.model_validate(config)
        assert kwargs['llm_kwargs']['max_tokens'] == 80000
        assert kwargs['api_base'] == API
        assert config['agent']['model_name'] == 'openai/Qwen/Qwen3.5-35B-A3B'
        assert config['agent']['override_timeout_sec'] is None
        for filename in ['task.toml', 'instruction.md']:
            assert (SOURCE / 'task_public_inputs' / old['task'] / filename).read_bytes() == (
                coordinator.TASKS / old['task'] / filename).read_bytes()
        path = configs / (name + '.json')
        write(path, config)
        rows.append(dict(name=name, task=old['task'], arm=old['arm'], seed=seed,
            stage=old['stage'], endpoint=API, pool=old['pool'], configuration=str(path),
            outcome=str(trials / name / 'outcome.json'), phase='registered'))
        readbacks.append(dict(name=name, seed=seed, reply_cap=80000, original_timeout=True))
    by = {(r['task'], r['arm'], r['stage']): json.loads(Path(r['configuration']).read_text()) for r in rows}
    for task in previous['tasks']:
        pair = [by[task, arm, 'full89'] for arm in ['base80k', 'full_semantic80k']]
        for config in pair:
            config['trial_name'] = 'PAIR'
            config['agent']['concurrency_group'] = 'PAIR'
            config['agent']['kwargs']['experiment_arm'] = 'PAIR'
        assert pair[0] == pair[1]
    assert len(rows) == 180 and sum(r['stage'] == 'full89' for r in rows) == 178
    assert all((SOURCE / f).read_bytes() == (old_source / f).read_bytes() for f in CORE_FILES)
    record = {k: v for k, v in previous.items() if k not in
              ['rows', 'hardware_migration', 'initial_registration_manifest', 'infrastructure_attempts']}
    record.update(rows=rows, source_snapshot=str(SOURCE), previous_source_snapshot=str(old_source),
        registered_at=stamp(), seed=SEED, local_TP=8, local_GPUs=list(range(8)),
        all_pairs_TP8=True, old_results_reused=False, full89_fresh_base_and_method=True,
        method_memory_and_core_identical_to_first_seed=True,
        admission='After primary full89 has terminal records, no live workers/coordinator and no inference requests; fresh native proof and mechanical quals before formal actors.',
        scope='Second matched seed on all original 89 tasks, including development tasks; repeated-seed validation, not untouched holdout.',
        fixed_before_this_seed_grades=True)
    write(MANIFEST, record)
    write(ROOT / 'artifacts' / ('full80k_configuration_readback_' + TAG + '.json'),
          dict(configurations=readbacks, matched_pairs=89, pair_parameters_match=True,
               core_sources_identical=True, source_memory_identical=True,
               per_arm_concurrency=4, actual_formal_model_calls=0))
    return record


def wait_then_schedule():
    if WAIT.exists() and process_live(json.loads(WAIT.read_text())['pid']):
        raise RuntimeError('Existing admission process is live')
    state = dict(pid=os.getpid(), phase='waiting_primary_full89', started_at=stamp(),
                 previous_queue=str(PREVIOUS_QUEUE), new_manifest=str(MANIFEST), formal_model_calls=0)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while True:
        previous = json.loads(PREVIOUS_QUEUE.read_text())
        live_workers = [r['pid'] for r in previous['rows'] if r.get('pid') and process_live(r['pid'])]
        all_terminal = all(r['phase'] == 'driver_terminal' for r in previous['rows'])
        coordinator_live = process_live(previous['pid'])
        state.update(checked_at=stamp(), previous_coordinator_live=coordinator_live,
                     previous_live_workers=len(live_workers), previous_all_terminal=all_terminal)
        if all_terminal and not live_workers and not coordinator_live:
            try:
                with opener.open(API.removesuffix('/v1') + '/get_load', timeout=10) as response:
                    loads = json.load(response)
                idle = all(x['num_reqs'] == 0 and x['num_waiting_reqs'] == 0 for x in loads)
                state['inference_idle_verified'] = idle
                if idle:
                    break
            except Exception as error:
                state['endpoint_observation_error'] = type(error).__name__
        write(WAIT, state)
        time.sleep(30)
    state.update(phase='fresh_native_check', checked_at=stamp())
    write(WAIT, state)
    command = [PYTHON, str(SOURCE / 'scripts/verify_full_action_semantic_round84.py'),
        '--api', API, '--model', 'Qwen/Qwen3.5-35B-A3B',
        '--tokenizer-path', '/cpfs01/models/Qwen/Qwen3.5-35B-A3B',
        '--request-timeout', '600', '--output', str(NATIVE_PROOF)]
    with (ROOT / 'logs' / ('native_' + TAG + '.log')).open('x') as stream:
        native = subprocess.Popen(command, cwd=SOURCE, stdin=subprocess.DEVNULL,
                                  stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    state['native_probe_pid'] = native.pid
    write(WAIT, state)
    native.wait()
    proof = json.loads(NATIVE_PROOF.read_text())
    if native.returncode or not proof.get('passed'):
        state.update(phase='native_check_failed', finished_at=stamp())
        write(WAIT, state)
        return
    state.update(phase='admitted_to_fresh_qualification_and_full89', admitted_at=stamp())
    write(WAIT, state)
    coordinator.schedule()
    state.update(phase='second_seed_terminal', finished_at=stamp())
    write(WAIT, state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--after-primary', action='store_true')
    parser.add_argument('--trial')
    parser.add_argument('--analyze', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(dict(registered=len(prepare()['rows']), formal_trials=178,
                              seed=SEED, reply_cap=80000, per_arm_concurrency=4)))
    elif args.after_primary:
        wait_then_schedule()
    elif args.trial:
        asyncio.run(coordinator.trial(args.trial))
    elif args.analyze:
        print(json.dumps(coordinator.analyze()['official_score_pairs']))
