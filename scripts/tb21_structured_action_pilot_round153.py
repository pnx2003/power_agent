"""Fresh local six-task comparison: native thought plus grammar versus native."""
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

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_full80k_round84 import official_score_valid
from scripts.tb21_grounded_repair_round73 import write

ART = ROOT / 'artifacts'
TAG = 'qwen35_structured_action_pilot_round153_20261016'
SOURCE = ART / ('tb21_source_' + TAG)
MANIFEST = ART / ('tb21_manifest_' + TAG + '.json')
QUEUE = ART / ('tb21_queue_' + TAG + '.json')
PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
API = 'http://127.0.0.1:18610/v1'


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    proof = json.loads((ART / 'structured_action_transport_round152_20261016/pilot_readiness.json').read_text())
    assert proof['ready_for_original_budget_pilot'] and proof['reasoning_state_machine_verified']
    from harbor.models.trial.config import TrialConfig
    original = json.loads((ART / 'tb21_manifest_qwen35_prefix_native_baseline_round129_20261016.json').read_text())
    eligible = []
    for row in sorted(original['rows'], key=lambda r: r['task']):
        config = json.loads(Path(row['configuration']).read_text())
        if config['agent']['kwargs']['sampling_budget_sec'] <= 900:
            eligible.append(row)
    tasks = eligible[:6]
    previous = json.loads((ART / 'tb21_manifest_qwen35_context_contrast_pilot_round146_20261016.json').read_text())
    shutil.copytree(previous['source_snapshot'], SOURCE, ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['power_agent/structured_action_sampling_round152.py', 'scripts/tb21_structured_action_pilot_round153.py']:
        shutil.copyfile(ROOT / name, SOURCE / name)
    instrument = (SOURCE / 'scripts/tb21_two_machine_round68.py').read_text()
    assert 'TB21LocalSamplingAgent=getattr(importlib.import_module(agent_module),agent_class)' in instrument
    marker = "                req.extensions['tb68_requested_output']=body.get('sampling_params',{}).get('max_new_tokens')"
    instrument = instrument.replace(marker, marker + "\n                req.extensions['tb153_reasoning']=body.get('require_reasoning',False)\n                req.extensions['tb153_schema']=body.get('sampling_params',{}).get('json_schema')\n                req.extensions['tb153_scalar']=isinstance(body.get('input_ids',[None])[0],int)")
    instrument = instrument.replace("requested_output=resp.request.extensions.get('tb68_requested_output')",
                                    "requested_output=resp.request.extensions.get('tb68_requested_output'), require_reasoning=resp.request.extensions.get('tb153_reasoning'), action_schema=resp.request.extensions.get('tb153_schema'), scalar_input=resp.request.extensions.get('tb153_scalar')")
    (SOURCE / 'scripts/tb21_two_machine_round68.py').write_text(instrument)
    configs = ART / ('tb21_configs_' + TAG)
    configs.mkdir()
    rows = []
    for original_row in tasks:
        for arm in ['structured_action', 'base80k']:
            config = json.loads(Path(original_row['configuration']).read_text())
            name = f'tb21-{arm}-{original_row["task"]}-{TAG}'
            config.update(trial_name=name, trials_dir=str(ART / ('tb21_trials_' + TAG)))
            config['agent']['concurrency_group'] = name
            config['agent'].update(name='native-thinking-structured-action' if arm == 'structured_action' else 'fresh-native-reference',
                                   import_path=('power_agent.structured_action_sampling_round152:StructuredActionAgent' if arm == 'structured_action'
                                                else 'power_agent.full_action_semantic_sampling_round84:FullActionSemanticTB21Agent'))
            kwargs = config['agent']['kwargs']
            kwargs.update(experiment_arm=arm, api_base=API, sampling_seed=2026106101,
                          repair_index_path=str(SOURCE / 'repair_memory.json'),
                          experience_index_path=str(SOURCE / 'compiled_training_experience.json'))
            assert kwargs['llm_kwargs']['max_tokens'] == 80000
            assert kwargs['llm_kwargs']['native_generated_token_query'] is False
            TrialConfig.model_validate(config)
            path = configs / (name + '.json')
            write(path, config)
            rows.append(dict(name=name, task=original_row['task'], arm=arm, endpoint=API, seed=2026106101,
                             pool='validation', stage='structured_action_pilot6', configuration=str(path),
                             outcome=str(Path(config['trials_dir']) / name / 'outcome.json'),
                             archive_ready_file=original_row.get('archive_ready_file'), phase='registered'))
    manifest = dict(registered_at=datetime.now(timezone.utc).isoformat(), rows=rows,
                    tasks=[r['task'] for r in tasks], source_snapshot=str(SOURCE), model='Qwen3.5-35B-A3B',
                    reply_cap=80000, seed=2026106101, max_new_actors=2, shared_endpoint_cap=8,
                    original_resources_and_timeouts=True, natural_thinking=True, critic_calls=0,
                    policy='T1 native autoregression; before natural thinking-close all tokens permitted, afterwards project onto exact action JSON grammar. Single scalar request per complete reply, server-side automatic batching.',
                    mathematical_scope='At each constrained step q=p*1_A/p(A) uniquely minimizes KL(q||p) over distributions supported on grammar-admissible A. This is a local syntactic projection, not global success conditioning or a task improvement theorem.',
                    transport_proof='artifacts/structured_action_transport_round152_20261016/pilot_readiness.json',
                    transport_limits='The original1024-token scalar diagnostic retained natural thinking but did not finish it; no complete3-case transport proof is claimed. Full80k/original-timeout trials test complete calls.',
                    sampling_density='Grammar-maskedT1 proposal and reference; no unrestricted reference logprob claim.',
                    task_selection='First6 alphabetical original89 tasks with original agent budget<=900s, same set as round146; no parser-error, reward or seed based task selection.',
                    scope='Twelve exploratory fresh task runs, all registered before any new grades. Benchmark historically exposed. Whole-task official rewards against fresh native are required; schema validity alone is not success.')
    write(MANIFEST, manifest)
    return manifest


def analyze():
    manifest = json.loads(MANIFEST.read_text())
    records = []
    for row in manifest['rows']:
        path = Path(row['outcome'])
        outcome = json.loads(path.read_text()) if path.exists() else {}
        errors = 0
        event_path = path.parent / 'agent/cumulative_mcmc_events.jsonl'
        if event_path.exists():
            with event_path.open() as stream:
                for line in stream:
                    event = json.loads(line)
                    if event.get('event') == 'sample' and event.get('observation', '').startswith('Previous response had parsing errors:'):
                        errors += 1
        records.append(dict(task=row['task'], arm=row['arm'], phase=outcome.get('phase', 'pending'), outcome=str(path),
                            official_valid=official_score_valid(outcome), reward=outcome.get('raw_reward'),
                            resources=outcome.get('actual_resources_verified', False), cleanup=outcome.get('cleanup_complete', False),
                            billing=outcome.get('output_charge_verified', False), physical_RPC=outcome.get('physical_RPC'),
                            output_charge=outcome.get('output_charge'), public_parser_error_replies=errors))
    pairs = []
    for task in manifest['tasks']:
        by_arm = {r['arm']: r for r in records if r['task'] == task and r['official_valid']}
        if len(by_arm) == 2:
            pairs.append(dict(task=task, method=by_arm['structured_action']['reward'], native=by_arm['base80k']['reward']))
    comparison = dict(pairs=len(pairs), method_successes=sum(r['method'] == 1 for r in pairs),
                      native_successes=sum(r['native'] == 1 for r in pairs), wins=sum(r['method'] > r['native'] for r in pairs),
                      losses=sum(r['method'] < r['native'] for r in pairs), records=pairs)
    result = dict(at=datetime.now(timezone.utc).isoformat(), planned=len(records), valid=sum(r['official_valid'] for r in records),
                  complete=all(r['official_valid'] and r['resources'] and r['cleanup'] for r in records),
                  complete_cost_accounting=all(r['billing'] for r in records), comparison=comparison, records=records)
    write(ART / ('tb21_analysis_' + TAG + '.json'), result)
    return result


def schedule(resume=False):
    manifest = prepare()
    if QUEUE.exists():
        queue = json.loads(QUEUE.read_text())
        assert resume and not process_live(queue['pid'])
    else:
        queue = dict(rows=manifest['rows'])
    queue.update(pid=os.getpid(), phase='running_registered_pilot')
    while True:
        for row in queue['rows']:
            if row['phase'] == 'driver_started' and not process_live(row['pid']):
                row['phase'] = 'driver_terminal'
        active = sum(r['phase'] == 'driver_started' for r in queue['rows'])
        for row in queue['rows']:
            if active >= 2:
                break
            if row['phase'] != 'registered':
                continue
            if row.get('archive_ready_file') and not Path(row['archive_ready_file']).exists():
                continue
            with (ROOT / 'logs' / (row['name'] + '.log')).open('x') as stream:
                child = subprocess.Popen([PYTHON, str(SOURCE / 'scripts' / Path(__file__).name), '--trial', row['name']],
                                          cwd=SOURCE, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            row.update(phase='driver_started', pid=child.pid)
            active += 1
        queue['at'] = datetime.now(timezone.utc).isoformat()
        write(QUEUE, queue)
        analyze()
        if all(r['phase'] == 'driver_terminal' for r in queue['rows']):
            queue['phase'] = 'terminal'
            write(QUEUE, queue)
            return
        time.sleep(15)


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
