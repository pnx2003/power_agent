"""Registered 16-task four-policy single-path screen across local and remote148."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_full80k_round84 import official_score_valid
from scripts.tb21_grounded_repair_round73 import write

ART = ROOT / 'artifacts'
TAG = 'qwen35_two_endpoint_sampling_round162_20261016'
SOURCE = ART / ('tb21_source_' + TAG)
MANIFEST = ART / ('tb21_manifest_' + TAG + '.json')
QUEUE = ART / ('tb21_queue_' + TAG + '.json')
REPORT = ART / ('tb21_analysis_' + TAG + '.json')
PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
ENDPOINTS = ['http://127.0.0.1:18610/v1', 'http://109.22.128.148:18600/v1']
ARMS = ['native_stats', 'code_recipe', 'general_recipe', 'feedback_recipe']
PROOF = ART / 'two_endpoint_general_recipe_transport_round161_20261016.json'


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    from dotenv import load_dotenv
    from harbor.models.trial.config import TrialConfig
    from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent
    from power_agent.feedback_recipe_round161 import FeedbackRecipeAgent
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    original = json.loads((ART / 'tb21_manifest_qwen35_prefix_native_baseline_round129_20261016.json').read_text())
    development = json.loads((ART / 'tb21_manifest_qwen35_distinct_methods_round106_20261015.json').read_text())
    tasks = development['tasks']
    previous = json.loads((ART / 'tb21_manifest_qwen35_code_recipe_pilot_round158_20261016.json').read_text())
    shutil.copytree(previous['source_snapshot'], SOURCE, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['power_agent/code_recipe_sampling_round157.py', 'power_agent/feedback_recipe_round161.py',
                 'scripts/tb21_two_endpoint_sampling_round162.py']:
        shutil.copyfile(ROOT / name, SOURCE / name)
    configs = ART / ('tb21_configs_' + TAG)
    configs.mkdir(exist_ok=True)
    rows = []
    for index, task in enumerate(tasks):
        base = next(r for r in original['rows'] if r['task'] == task)
        endpoint = ENDPOINTS[index % 2]
        # Rotate submission order across tasks without consulting outcomes.
        order = ARMS[index % len(ARMS):] + ARMS[:index % len(ARMS)]
        for arm in order:
            config = json.loads(Path(base['configuration']).read_text())
            name = f'tb21-{arm}-{task}-{TAG}'
            config.update(trial_name=name, trials_dir=str(ART / ('tb21_trials_' + TAG)))
            adaptive = arm in ['general_recipe', 'feedback_recipe']
            config['agent'].update(name='single-path-' + arm, concurrency_group=name,
                import_path=('power_agent.feedback_recipe_round161:FeedbackRecipeAgent' if adaptive else
                             'power_agent.code_recipe_sampling_round157:CodeRecipeAgent'))
            kwargs = config['agent']['kwargs']
            kwargs.update(experiment_arm=arm, api_base=endpoint,
                          repair_index_path=str(SOURCE / 'repair_memory.json'),
                          experience_index_path=str(SOURCE / 'compiled_training_experience.json'))
            TrialConfig.model_validate(config)
            cls = FeedbackRecipeAgent if adaptive else CodeRecipeAgent
            agent = cls(model_name=config['agent']['model_name'], logs_dir=ART, **kwargs)
            assert agent._llm.max_tokens == 80000
            assert not agent._llm.full_action_mh
            path = configs / (name + '.json')
            write(path, config)
            rows.append(dict(name=name, task=task, arm=arm, endpoint=endpoint, seed=base['seed'],
                             pool='sampling-screen', stage='screen16', configuration=str(path),
                             outcome=str(Path(config['trials_dir']) / name / 'outcome.json'),
                             archive_ready_file=base.get('archive_ready_file'), phase='registered'))
    manifest = dict(registered_at=datetime.now(timezone.utc).isoformat(), rows=rows, tasks=tasks, arms=ARMS,
                    source_snapshot=str(SOURCE), model='Qwen3.5-35B-A3B', endpoints=ENDPOINTS,
                    endpoint_assignment='Existing round106 task-list index modulo2; all four arms of a task on the same endpoint.',
                    task_selection='Entire pre-existing16-task development screen, historically reward-stratified in round106. Explicitly exploratory, no independent holdout claim.',
                    original_resources_and_timeouts=True, reply_cap=80000, max_actors_per_endpoint=4,
                    shared_endpoint_cap=8, matching_telemetry_topn=64, extra_candidate_paths=0, critic_forwards=0,
                    methods=dict(native_stats='T1,p1,k-1,presence0', code_recipe='T.6,p.95,k20,presence0',
                                 general_recipe='T1,p.95,k20,presence1.5',
                                 feedback_recipe='Coding parameters normally; general parameters if latest public tool delta contains a fixed error-line pattern. Decide before drawing the reply.'),
                    primary_comparisons=['feedback_recipe/native_stats', 'feedback_recipe/code_recipe'],
                    secondary_comparisons=['general_recipe/native_stats', 'code_recipe/native_stats'],
                    common='Natural thinking, original prompt/agent loop and resources, one emitted path. Request seed=None; current FlashInfer deterministic sampling disabled. All responses and unknown costs retained.',
                    mathematical_scope='At a fixed state and final admissible support, temperature/presence transform optimizes a local entropy/novelty regularized objective. No true-Q or task-improvement guarantee.',
                    screening_rule='Complete registered16 tasks for each arm. Report paired wins/losses by endpoint and jointly by task. A promising candidate must beat fresh native and coding controls; select only after full screen, then confirm on remaining disjoint tasks. No positive partial-result stopping.',
                    formal_start_gate=str(PROOF))
    write(MANIFEST, manifest)
    return manifest


def analyze():
    manifest = json.loads(MANIFEST.read_text())
    records = []
    for row in manifest['rows']:
        path = Path(row['outcome'])
        outcome = json.loads(path.read_text()) if path.exists() else {}
        records.append(dict(task=row['task'], arm=row['arm'], endpoint=row['endpoint'],
                            phase=outcome.get('phase', 'pending'), valid=official_score_valid(outcome),
                            reward=outcome.get('raw_reward'), resources=outcome.get('actual_resources_verified', False),
                            cleanup=outcome.get('cleanup_complete', False), billing=outcome.get('output_charge_verified', False),
                            physical_RPC=outcome.get('physical_RPC'), outcome=str(path)))
    comparisons = {}
    for left, right in [('feedback_recipe', 'native_stats'), ('feedback_recipe', 'code_recipe'),
                        ('general_recipe', 'native_stats'), ('code_recipe', 'native_stats')]:
        by_endpoint = {}
        for endpoint in ENDPOINTS + ['all']:
            pairs = []
            for task in manifest['tasks']:
                items = {r['arm']: r for r in records if r['task'] == task and r['valid']
                         and (endpoint == 'all' or r['endpoint'] == endpoint)}
                if left in items and right in items:
                    pairs.append(dict(task=task, left=items[left]['reward'], right=items[right]['reward']))
            wins = sum(p['left'] > p['right'] for p in pairs)
            losses = sum(p['left'] < p['right'] for p in pairs)
            by_endpoint[endpoint] = dict(pairs=len(pairs), left_successes=sum(p['left'] == 1 for p in pairs),
                right_successes=sum(p['right'] == 1 for p in pairs), wins=wins, losses=losses,
                exact_pvalue=min(1., 2*sum(math.comb(wins + losses, k) for k in range(min(wins, losses)+1)) / 2**(wins + losses)) if wins + losses else 1., records=pairs)
        comparisons[left + '/' + right] = by_endpoint
    costs = dict(requests=0, responses=0, known_input_tokens=0, known_output_tokens=0)
    for r in records:
        for k in costs:
            costs[k] += (r['physical_RPC'] or {}).get(k, 0)
    attempts = []
    for row in manifest.get('implementation_attempts', []):
        path = Path(row['outcome'])
        outcome = json.loads(path.read_text()) if path.exists() else {}
        attempts.append(dict(name=row['name'], outcome=str(path), phase=outcome.get('phase'),
                             reward=outcome.get('raw_reward'), cleanup=outcome.get('cleanup_complete'),
                             physical_RPC=outcome.get('physical_RPC'), excluded_from_method_comparison=True))
        for k in costs:
            costs[k] += (outcome.get('physical_RPC') or {}).get(k, 0)
    report = dict(at=datetime.now(timezone.utc).isoformat(), planned=len(records), valid=sum(r['valid'] for r in records),
                  complete=all(r['valid'] and r['resources'] and r['cleanup'] for r in records),
                  complete_cost_accounting=all(r['billing'] for r in records), comparisons=comparisons,
                  costs=costs, unknown_final_usage_requests=costs['requests'] - costs['responses'], records=records,
                  retained_implementation_attempts=attempts,
                  scope='Fixed development screen; all current partial comparisons exploratory. No method selected or task-gain confirmation before full screen.')
    write(REPORT, report)
    return report


def schedule(resume=False):
    manifest = prepare()
    if QUEUE.exists():
        queue = json.loads(QUEUE.read_text())
        assert resume and not process_live(queue['pid'])
    else:
        queue = dict(rows=manifest['rows'])
    queue.update(pid=os.getpid(), phase='waiting_two_endpoint_transport')
    while True:
        running = queue['rows'] + queue.get('implementation_attempts', [])
        for row in running:
            if row['phase'] == 'driver_started' and not process_live(row['pid']):
                row['phase'] = 'driver_terminal'
        proof = json.loads(PROOF.read_text()) if PROOF.exists() else {}
        if proof.get('complete') and proof.get('passed'):
            queue['phase'] = 'running_fixed_screen16'
            for endpoint in ENDPOINTS:
                active = sum(r['phase'] == 'driver_started' and r['endpoint'] == endpoint for r in running)
                for row in queue['rows']:
                    if active >= manifest['max_actors_per_endpoint']:
                        break
                    if row['endpoint'] != endpoint or row['phase'] != 'registered':
                        continue
                    if row.get('archive_ready_file') and not Path(row['archive_ready_file']).exists():
                        continue
                    with (ROOT / 'logs' / (row['name'] + '.log')).open('x') as stream:
                        child = subprocess.Popen([PYTHON, str(SOURCE / 'scripts' / Path(__file__).name), '--trial', row['name']],
                                                 cwd=SOURCE, stdin=subprocess.DEVNULL, stdout=stream,
                                                 stderr=subprocess.STDOUT, start_new_session=True)
                    row.update(phase='driver_started', pid=child.pid)
                    active += 1
        queue['at'] = datetime.now(timezone.utc).isoformat()
        write(QUEUE, queue)
        analyze()
        if all(r['phase'] == 'driver_terminal' for r in running):
            queue['phase'] = 'terminal'
            write(QUEUE, queue)
            return
        time.sleep(20)


async def trial(name):
    sys.path[:0] = [str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
    from scripts import tb21_two_machine_round68 as driver
    driver.SOURCE, driver.MANIFEST = SOURCE, MANIFEST
    await driver.trial(name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--schedule', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--analyze', action='store_true')
    parser.add_argument('--trial')
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(dict(trials=len(prepare()['rows']))))
    elif args.schedule or args.resume:
        schedule(args.resume)
    elif args.analyze:
        print(json.dumps(analyze(), indent=2))
    elif args.trial:
        asyncio.run(trial(args.trial))
