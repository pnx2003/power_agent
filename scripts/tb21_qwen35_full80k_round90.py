"""Fresh local Qwen3.5 Terminal-Bench pairs, 80k replies, four actors per arm."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts import tb21_full80k_round84 as coordinator
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_grounded_repair_round73 import write

TAG = 'qwen35_round90_20261014'
MODEL = 'Qwen/Qwen3.5-35B-A3B'
MODEL_PATH = '/cpfs01/models/Qwen/Qwen3.5-35B-A3B'
API = 'http://127.0.0.1:18610/v1'
SOURCE = ROOT / 'artifacts' / ('tb21_full80k_source_' + TAG)
MANIFEST = ROOT / 'artifacts' / ('tb21_full80k_manifest_' + TAG + '.json')
QUEUE = ROOT / 'artifacts' / ('tb21_full80k_queue_' + TAG + '.json')
ANALYSIS = ROOT / 'artifacts' / ('tb21_full80k_analysis_' + TAG + '.json')
NATIVE_PROOF = ROOT / 'artifacts' / ('full_action_native_' + TAG + '.json')
MONITOR = ROOT / 'artifacts' / ('full80k_live_monitor_' + TAG + '.json')

coordinator.TAG = TAG
coordinator.SOURCE = SOURCE
coordinator.MANIFEST = MANIFEST
coordinator.STATE = QUEUE
coordinator.REPORT = ANALYSIS
coordinator.API = API
coordinator.NATIVE_PROOF = NATIVE_PROOF
coordinator.WORKER_SCRIPT = SOURCE / 'scripts/tb21_qwen35_full80k_round90.py'
from scripts.refill_zero_call_images_round98 import recover
coordinator.RECOVERY_HOOK = lambda manifest, rows: recover(coordinator, manifest, rows)


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    previous = json.loads((ROOT / 'artifacts/tb21_full80k_manifest_round84_20261013.json').read_text())
    previous_source = Path(previous['source_snapshot'])
    shutil.copytree(previous_source, SOURCE, ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['tb21_full80k_round84.py', 'tb21_qwen35_full80k_round90.py',
                 'monitor_full80k_round85.py', 'tb21_classic_store_recovery_round89.py']:
        shutil.copyfile(ROOT / 'scripts' / name, SOURCE / 'scripts' / name)
    configs = ROOT / 'artifacts' / ('tb21_full80k_configs_' + TAG)
    configs.mkdir()
    trials = ROOT / 'artifacts' / ('tb21_full80k_trials_' + TAG)
    template_row = next(r for r in previous['rows'] if r['stage'] == 'qualification' and r['arm'] == 'base80k')
    template = json.loads(Path(template_row['configuration']).read_text())
    rows = []
    checks = []
    for old in previous['rows']:
        task, arm, seed, stage = (old[k] for k in ['task', 'arm', 'seed', 'stage'])
        name = f'tb21-{arm}-{task}-local-seed{seed}-{TAG}'
        config = json.loads(json.dumps(template))
        config.update(task=dict(path=str(coordinator.TASKS / task)), trial_name=name, trials_dir=str(trials))
        config['agent'].update(name='tb21-qwen35-full80k-round90', model_name='openai/' + MODEL,
            concurrency_group=name, override_timeout_sec=None)
        kwargs = config['agent']['kwargs']
        import tomllib
        task_spec = tomllib.loads((coordinator.TASKS / task / 'task.toml').read_text())
        timeout = task_spec['agent']['timeout_sec']
        kwargs.update(experiment_arm=arm, api_base=API, sampling_seed=seed,
            repair_index_path=str(SOURCE / 'repair_memory.json'),
            experience_index_path=str(SOURCE / 'compiled_training_experience.json'),
            sampling_budget_sec=timeout, sampling_boundary_reserve_sec=min(90, timeout / 10))
        kwargs['llm_kwargs'].update(max_tokens=80000, max_input_tokens=262144,
            tokenizer_path=MODEL_PATH, request_timeout_sec=timeout)
        config['environment']['import_path'] = 'scripts.tb21_classic_store_recovery_round89:ClassicStoreEnvironment'
        config['environment']['kwargs']['manual_release'] = True
        path = configs / (name + '.json')
        write(path, config)
        public = SOURCE / 'task_public_inputs' / task
        assert all((public / filename).read_bytes() == (coordinator.TASKS / task / filename).read_bytes()
                   for filename in ['instruction.md', 'task.toml'])
        rows.append(dict(name=name, task=task, arm=arm, seed=seed, stage=stage,
            endpoint=API, pool='full' if arm == 'base80k' else 'validation',
            configuration=str(path), outcome=str(trials / name / 'outcome.json'), phase='registered'))
        checks.append(dict(name=name, model=config['agent']['model_name'], max_tokens=kwargs['llm_kwargs']['max_tokens'],
            endpoint=API, original_agent_timeout=timeout, agent_override=None,
            public_task_unchanged=True, manual_release=True))
    record = {k:v for k,v in previous.items() if k not in ['rows', 'infrastructure_attempts']}
    record.update(rows=rows, source_snapshot=str(SOURCE), previous_source_snapshot=str(previous_source),
        registered_at=datetime.now(timezone.utc).isoformat(), model=MODEL, model_path=MODEL_PATH,
        available_endpoint_at_registration=API, local_TP=2, local_GPUs=[6,7], per_endpoint_maximum=8,
        pool_limits=dict(full=4, validation=4), old_results_reused=False,
        environment_changes_from_previous_round=['classic image store for both arms', 'manual_release true for both arms; explicit stop/delete'],
        recovery_memory_unchanged_from_previous_round=True,
        frozen_method_source_unchanged=all((SOURCE / f).read_bytes() == (previous_source / f).read_bytes()
            for f in ['power_agent/full_action_semantic_sampling_round84.py',
                      'power_agent/semantic_repair_sampling_round77.py',
                      'power_agent/tb21_completion_aware_round68.py']))
    assert len(rows) == 180 and sum(r['stage'] == 'full89' for r in rows) == 178
    by = {(r['task'],r['arm'],r['stage']):json.loads(Path(r['configuration']).read_text()) for r in rows}
    pair_checks = []
    for task in previous['tasks']:
        base, method = [json.loads(json.dumps(by[task,arm,'full89'])) for arm in ['base80k','full_semantic80k']]
        for c in [base,method]:
            c['trial_name'] = 'PAIR'
            c['agent']['concurrency_group'] = 'PAIR'
            c['agent']['kwargs']['experiment_arm'] = 'PAIR'
        assert base == method
        pair_checks.append(task)
    write(MANIFEST, record)
    write(ROOT / 'artifacts' / ('full80k_configuration_readback_' + TAG + '.json'),
          dict(configurations=checks, matched_pairs=len(pair_checks), pair_parameters_match=True,
               source_unchanged=record['frozen_method_source_unchanged'], model=MODEL, per_arm_concurrency=4))
    return record


def monitor():
    from scripts import monitor_full80k_round85 as observer
    observer.QUEUE = QUEUE
    observer.OUTPUT = MONITOR
    observer.HEALTH_URL = API.removesuffix('/v1') + '/health'
    while True:
        result = observer.observe()
        print(json.dumps(dict(at=result['at'], phases=result['phases'], pairs=result['official_score_pairs'],
                              health=result['health'], coordinator_live=result['coordinator_live'])), flush=True)
        if result['phases'].get('terminal',0) == 178:
            break
        time.sleep(45)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--schedule', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--monitor', action='store_true')
    parser.add_argument('--trial')
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(dict(registered=len(prepare()['rows']), formal_trials=178, model=MODEL, reply_cap=80000, per_arm_concurrency=4)))
    elif args.schedule or args.resume:
        coordinator.schedule(resume=args.resume)
    elif args.trial:
        asyncio.run(coordinator.trial(args.trial))
    elif args.monitor:
        monitor()


if __name__ == '__main__':
    main()
