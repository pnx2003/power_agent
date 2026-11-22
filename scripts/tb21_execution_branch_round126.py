"""Qwen3.5 executed two-step sampling versus matched one-path public feedback."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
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

TAG = 'qwen35_execution_branch_round126_20261015'
SOURCE = ROOT / 'artifacts' / ('tb21_source_' + TAG)
MANIFEST = ROOT / 'artifacts' / ('tb21_manifest_' + TAG + '.json')
QUEUE = ROOT / 'artifacts' / ('tb21_queue_' + TAG + '.json')
REPORT = ROOT / 'artifacts' / ('tb21_analysis_' + TAG + '.json')
PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
TASKS = ['multi-source-data-merger', 'pytorch-model-recovery', 'portfolio-optimization']
ARMS = ['public_feedback', 'execution_branch', 'execution_best2', 'confidence_power']


def stamp():
    return datetime.now(timezone.utc).isoformat()


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    previous = json.loads((ROOT / 'artifacts/tb21_full80k_manifest_qwen35_round90_20261014.json').read_text())
    shutil.copytree(previous['source_snapshot'], SOURCE, ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['execution_branch_sampling_round126.py', 'execution_probes_round126.py', 'execution_resampling.py']:
        shutil.copyfile(ROOT / 'power_agent' / name, SOURCE / 'power_agent' / name)
    shutil.copyfile(Path(__file__), SOURCE / 'scripts' / Path(__file__).name)
    driver = SOURCE / 'scripts/tb21_two_machine_round68.py'
    old = 'from power_agent.full_action_semantic_sampling_round84 import FullActionSemanticTB21Agent as TB21LocalSamplingAgent'
    new = 'from power_agent.execution_branch_sampling_round126 import ExecutionBranchAgent as TB21LocalSamplingAgent'
    assert old in driver.read_text()
    driver.write_text(driver.read_text().replace(old, new))
    configs = ROOT / 'artifacts' / ('tb21_configs_' + TAG)
    configs.mkdir()
    rows, references = [], []
    from harbor.models.trial.config import TrialConfig
    for task in TASKS:
        old = next(r for r in previous['rows'] if r['task'] == task and r['arm'] == 'base80k' and r['stage'] == 'full89')
        baseline = json.loads(Path(old['outcome']).read_text())
        references.append(dict(task=task, outcome=old['outcome'], reward=baseline.get('raw_reward'),
                               official_valid=official_score_valid(baseline), scope='Historical reference only.'))
        for arm in ARMS:
            config = json.loads(Path(old['configuration']).read_text())
            name = f'tb21-{arm}-{task}-{TAG}'
            config.update(trial_name=name, trials_dir=str(ROOT / 'artifacts' / ('tb21_trials_' + TAG)))
            config['agent'].update(name='tb21-executed-branch-round126', concurrency_group=name,
                                  import_path='power_agent.execution_branch_sampling_round126:ExecutionBranchAgent')
            kwargs = config['agent']['kwargs']
            kwargs.update(experiment_arm=arm, probe_task=task,
                probe_program=str(SOURCE / 'power_agent/execution_probes_round126.py'),
                branch_horizon=2, resample_beta=4.,
                repair_index_path=str(SOURCE / 'repair_memory.json'),
                experience_index_path=str(SOURCE / 'compiled_training_experience.json'))
            assert kwargs['llm_kwargs']['max_tokens'] == 80000
            assert kwargs['api_base'] == 'http://127.0.0.1:18610/v1'
            assert config['agent']['override_timeout_sec'] is None
            TrialConfig.model_validate(config)
            path = configs / (name + '.json')
            write(path, config)
            rows.append(dict(name=name, task=task, arm=arm, seed=kwargs['sampling_seed'],
                stage='development3', pool='full' if arm == 'public_feedback' else 'validation',
                endpoint=kwargs['api_base'], configuration=str(path),
                outcome=str(Path(config['trials_dir']) / name / 'outcome.json'), phase='registered'))
    record = dict(registered_at=stamp(), tasks=TASKS, arms=ARMS, rows=rows,
        source_snapshot=str(SOURCE), model='Qwen3.5-35B-A3B', TP=8, reply_cap=80000,
        seed=2026106101, per_arm_actor_limit=4, global_actor_limit=8,
        method='At up to two restorable boundaries, execute two independent two-turn continuations; apply frozen public-input checks, then sample exp(4*score) and retain the selected live filesystem and transcript.',
        control='One continuation with the same public checks and feedback timing; no alternative generation or resampling.',
        branch_trigger='First restorable state after at least two turns, then first pending completion, at most two events.',
        probe_scope=dict(
            merger='Original public JSON/CSV/Parquet values, source priority, merged schema and conflict contents.',
            pytorch='Original public weights preserved bytewise; TorchScript loading, state compatibility, allowed parameter changes and MSE on public dataset. Decoder convention disclosed in output.',
            portfolio='Original public baseline, 5000-asset correctness/speed and 8000-asset dense analytic fixture.'),
        partial_public_reward_not_official_reward=True, hidden_tests_used_online=False,
        same_original_images_resources_agent_and_verifier_limits=True,
        historical_references=references,
        limitations=['Three previously inspected development tasks, not a generalization claim.',
                    'Fixed handcrafted public probes; no claim of a generic verifier.',
                    'Finite local resampling, not exact full-task Gibbs/ETS/SMC.',
                    'All discarded generations, probes and snapshot overhead count against original task time.',
                    'No new seed search; the comparison changes the sampling algorithm.'])
    write(MANIFEST, record)
    return record


def analyze():
    manifest = json.loads(MANIFEST.read_text())
    trials = []
    for row in manifest['rows']:
        path = Path(row['outcome'])
        if not path.exists():
            continue
        outcome = json.loads(path.read_text())
        if outcome.get('phase') != 'terminal':
            continue
        metadata = (outcome.get('actor_metadata') or {}).get('metadata', {}).get('execution_branch_round126', {})
        events = metadata.get('branch_records', [])
        commands = {}
        event_path = path.parent / 'agent/cumulative_mcmc_events.jsonl'
        if event_path.exists():
            from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser
            parser = TerminusJSONPlainParser()
            for line in event_path.read_text().splitlines():
                event = json.loads(line)
                if event.get('event') == 'sample':
                    parsed = parser.parse_response(event['response'])
                    if not parsed.error:
                        commands[event['sample_id']] = tuple(c.keystrokes for c in parsed.commands)
        changed = []
        for event in events:
            primary, alternate = event.get('primary_sample_ids'), event.get('alternate_sample_ids')
            if primary and alternate and all(i in commands for i in primary + alternate):
                changed.append([commands[i] for i in primary] != [commands[i] for i in alternate])
        trials.append(dict(task=row['task'], arm=row['arm'], outcome=str(path),
            official_valid=official_score_valid(outcome), reward=outcome.get('raw_reward'),
            cleanup=outcome.get('cleanup_complete'), resources=outcome.get('actual_resources_verified'),
            billing_complete=outcome.get('output_charge_verified'), physical_RPC=outcome.get('physical_RPC'),
            seconds=outcome.get('seconds'), exception=outcome.get('original_exception'),
            driver_exception=outcome.get('driver_exception'), branch_events=events,
            probes=metadata.get('probe_records', []),
            invalid_probes=sum(not p.get('valid_probe', True) for p in metadata.get('probe_records', [])),
            command_comparable_events=len(changed), changed_command_events=sum(changed),
            alternatives_selected=sum(e['selected'] == 1 for e in events),
            score_discriminating_events=sum(len(set(e['scores'])) > 1 for e in events)))
    result = dict(at=stamp(), planned_trials=len(manifest['rows']), terminal_trials=len(trials), trials=trials,
        arms={}, paired=[], limitations=manifest['limitations'],
        implementation_attempts=manifest.get('implementation_attempts', []))
    for arm in ARMS:
        valid = [t for t in trials if t['arm'] == arm and t['official_valid']]
        result['arms'][arm] = dict(scored=len(valid), successes=sum(t['reward'] == 1 for t in valid))
    for task in TASKS:
        by = {t['arm']: t for t in trials if t['task'] == task and t['official_valid']}
        if len(by) >= 2 and 'public_feedback' in by:
            result['paired'].append(dict(task=task, feedback=by['public_feedback']['reward'],
                **{arm: by[arm]['reward'] for arm in ARMS if arm != 'public_feedback' and arm in by}))
    ledger = [t.get('physical_RPC') or {} for t in trials]
    ledger += [a.get('physical_RPC') or {} for a in manifest.get('implementation_attempts', [])]
    result['costs'] = dict(known_input_tokens=sum(d.get('known_input_tokens', 0) for d in ledger),
        known_output_tokens=sum(d.get('known_output_tokens', 0) for d in ledger),
        unknown_final_usage_requests=sum(d.get('requests', 0) - d.get('responses', 0) for d in ledger),
        implementation_attempts=len(manifest.get('implementation_attempts', [])),
        scope='Completed current trials plus all recorded implementation attempts; reported tokens, not GPU time. Active requests are not imputed.')
    write(REPORT, result)
    return result


def schedule(resume=False):
    manifest = json.loads(MANIFEST.read_text())
    if QUEUE.exists():
        state = json.loads(QUEUE.read_text())
        if not resume or process_live(state['pid']):
            raise RuntimeError('Queue already has a live coordinator; preserve original jobs.')
        state.update(pid=os.getpid(), phase='running', resumed_at=stamp())
    else:
        state = dict(pid=os.getpid(), phase='running', started_at=stamp(), rows=manifest['rows'])
    while True:
        rows = state['rows']
        for row in rows:
            if row['phase'] == 'driver_started' and not process_live(row['pid']):
                row['phase'] = 'driver_terminal'
        active = Counter(r['arm'] for r in rows if r['phase'] == 'driver_started')
        ready_file = manifest.get('archive_ready_file')
        if ready_file and not Path(ready_file).exists():
            state['phase'] = 'waiting_original_image_archives'
            write(QUEUE, state)
            time.sleep(15)
            continue
        first_task = manifest.get('first_task_admission_task', TASKS[0])
        admission_arms = manifest.get('mechanical_admission_arms', ARMS)
        first = [r for r in rows if r['task'] == first_task and r['arm'] in admission_arms]
        first_complete = all(r['phase'] == 'driver_terminal' for r in first)
        first_valid = False
        if first_complete:
            first_outcomes = [json.loads(Path(r['outcome']).read_text()) for r in first]
            first_valid = all(official_score_valid(d) and d.get('cleanup_complete') for d in first_outcomes)
            if manifest.get('first_task_mechanical_admission') and not first_valid:
                state['phase'] = 'first_task_pipeline_incomplete'
                write(QUEUE, state)
                analyze()
                return
        for row in rows:
            if row['phase'] != 'registered' or active[row['arm']] >= 4 or sum(active.values()) >= 8:
                continue
            if manifest.get('first_task_mechanical_admission') and row['task'] != first_task and not first_valid:
                continue
            if row.get('archive_ready_file') and not Path(row['archive_ready_file']).exists():
                continue
            with (ROOT / 'logs' / (row['name'] + '.log')).open('x') as stream:
                source = Path(row.get('source_snapshot', SOURCE))
                child = subprocess.Popen([PYTHON, str(source / 'scripts' / Path(__file__).name),
                    '--trial', row['name']], cwd=SOURCE, stdin=subprocess.DEVNULL,
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            row.update(phase='driver_started', pid=child.pid)
            active[row['arm']] += 1
        state['updated_at'] = stamp()
        write(QUEUE, state)
        analyze()
        if all(r['phase'] == 'driver_terminal' for r in rows):
            state.update(phase='terminal', finished_at=stamp())
            write(QUEUE, state)
            return
        time.sleep(15)


async def trial(name):
    manifest = json.loads(MANIFEST.read_text())
    row = next(r for r in manifest['rows'] if r['name'] == name)
    source = Path(row.get('source_snapshot', SOURCE))
    sys.path[:0] = [str(source), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
    from scripts import tb21_two_machine_round68 as driver
    driver.SOURCE, driver.MANIFEST = source, MANIFEST
    await driver.trial(name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--schedule', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--analyze', action='store_true')
    parser.add_argument('--trial')
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(dict(registered=len(prepare()['rows']), model='Qwen3.5-35B-A3B')))
    elif args.schedule or args.resume:
        schedule(resume=args.resume)
    elif args.trial:
        asyncio.run(trial(args.trial))
    else:
        print(json.dumps(analyze(), ensure_ascii=False, indent=2))
