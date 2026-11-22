"""Fresh six-task single-path comparison of the registered coding recipe."""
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
TAG = os.environ.get('TB21_CODE_RECIPE_STUDY', 'qwen35_code_recipe_pilot_round158_20261016')
API = os.environ.get('TB21_CODE_RECIPE_API', 'http://127.0.0.1:18610/v1')
TRANSPORT_PROOF = Path(os.environ.get('TB21_CODE_RECIPE_PROOF', str(ART / 'code_recipe_transport_round157_20261016/result.json')))
SOURCE = ART / ('tb21_source_' + TAG)
MANIFEST = ART / ('tb21_manifest_' + TAG + '.json')
QUEUE = ART / ('tb21_queue_' + TAG + '.json')
PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    from harbor.models.trial.config import TrialConfig
    from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent
    from dotenv import load_dotenv
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    proof = json.loads(TRANSPORT_PROOF.read_text())
    assert proof['complete'] and proof['same_forward_support_and_density_checks']
    old = json.loads((ART / 'tb21_manifest_qwen35_structured_action_pilot_round153_20261016.json').read_text())
    shutil.copytree(old['source_snapshot'], SOURCE, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['power_agent/code_recipe_sampling_round157.py', 'scripts/tb21_code_recipe_pilot_round158.py']:
        shutil.copyfile(ROOT / name, SOURCE / name)
    driver = SOURCE / 'scripts/tb21_two_machine_round68.py'
    text = driver.read_text()
    marker = "                req.extensions['tb68_requested_output']=body.get('sampling_params',{}).get('max_new_tokens')"
    assert marker in text
    text = text.replace(marker, marker + "\n                req.extensions['tb158_params']=body.get('sampling_params')\n                req.extensions['tb158_topn']=body.get('top_logprobs_num')")
    text = text.replace("requested_output=resp.request.extensions.get('tb68_requested_output')",
                        "requested_output=resp.request.extensions.get('tb68_requested_output'), sampling_params=resp.request.extensions.get('tb158_params'), top_logprobs_num=resp.request.extensions.get('tb158_topn')")
    driver.write_text(text)
    configs = ART / ('tb21_configs_' + TAG)
    configs.mkdir(exist_ok=True)
    rows = []
    for task in old['tasks']:
        original = next(r for r in old['rows'] if r['task'] == task and r['arm'] == 'base80k')
        for arm in ['code_recipe', 'native_stats']:
            config = json.loads(Path(original['configuration']).read_text())
            name = f'tb21-{arm}-{task}-{TAG}'
            config.update(trial_name=name, trials_dir=str(ART / ('tb21_trials_' + TAG)))
            config['agent'].update(name='single-path-' + arm, concurrency_group=name,
                                   import_path='power_agent.code_recipe_sampling_round157:CodeRecipeAgent')
            kwargs = config['agent']['kwargs']
            kwargs.update(experiment_arm=arm, api_base=API, repair_index_path=str(SOURCE / 'repair_memory.json'),
                          experience_index_path=str(SOURCE / 'compiled_training_experience.json'))
            TrialConfig.model_validate(config)
            # Validate the exact full constructor before any task is submitted.
            agent = CodeRecipeAgent(model_name=config['agent']['model_name'], logs_dir=ART, **kwargs)
            assert agent._llm.max_tokens == 80000
            assert agent._incumbent_temperature == (.6 if arm == 'code_recipe' else 1.)
            path = configs / (name + '.json')
            write(path, config)
            rows.append(dict(name=name, task=task, arm=arm, endpoint=API,
                             seed=original['seed'], pool='validation', stage='code_recipe_pilot6',
                             configuration=str(path), outcome=str(Path(config['trials_dir']) / name / 'outcome.json'),
                             archive_ready_file=original.get('archive_ready_file'), phase='registered'))
    manifest = dict(registered_at=datetime.now(timezone.utc).isoformat(), rows=rows, tasks=old['tasks'],
                    source_snapshot=str(SOURCE), model='Qwen3.5-35B-A3B', reply_cap=80000,
                    endpoint=API, transport_proof=str(TRANSPORT_PROOF),
                    max_new_actors=2, shared_endpoint_cap=8, original_resources_and_timeouts=True,
                    task_selection='Same alphabetical six tasks fixed in round153, no new reward-based selection.',
                    arms=dict(code_recipe=dict(temperature=.6, top_p=.95, top_k=20),
                              native_stats=dict(temperature=1., top_p=1., top_k=-1)),
                    common=dict(top_logprobs_num=64, presence_penalty=0., repetition_penalty=1.,
                                sampling_seed=None, natural_thinking=True, extra_student_paths=0, critic_calls=0),
                    density='Same-forward post-temperature logprob minus joint-filter log-normalizer; numerical float32 approximation. Recipe reference, not unrestricted T1.',
                    seed_scope='Original configured seed retained as bookkeeping; request seed explicitly None because current FlashInfer truncation rejects fixed seeds. No deterministic coupling claim.',
                    resource_regime=('Local round155 timestamped keepalive yielding policy' if '127.0.0.1' in API else
                                     'Remote148 DLC dlc1d3xde37u4zuq; no keepalive worker in actual process inventory. Same-node fresh method/control.'),
                    source_model_card='https://huggingface.co/Qwen/Qwen3.5-35B-A3B',
                    scope='Exploratory task efficacy on historically exposed tasks; neither the recipe nor transport tests prove improvement.')
    write(MANIFEST, manifest)
    return manifest


def analyze():
    manifest = json.loads(MANIFEST.read_text())
    records = []
    for row in manifest['rows']:
        path = Path(row['outcome'])
        outcome = json.loads(path.read_text()) if path.exists() else {}
        records.append(dict(task=row['task'], arm=row['arm'], outcome=str(path),
                            phase=outcome.get('phase', 'pending'), valid=official_score_valid(outcome),
                            reward=outcome.get('raw_reward'), resources=outcome.get('actual_resources_verified', False),
                            cleanup=outcome.get('cleanup_complete', False), billing=outcome.get('output_charge_verified', False),
                            physical_RPC=outcome.get('physical_RPC')))
    pairs = []
    for task in manifest['tasks']:
        arms = {r['arm']: r for r in records if r['task'] == task and r['valid']}
        if len(arms) == 2:
            pairs.append(dict(task=task, method=arms['code_recipe']['reward'], native=arms['native_stats']['reward']))
    result = dict(at=datetime.now(timezone.utc).isoformat(), planned=12, valid=sum(r['valid'] for r in records),
                  complete=all(r['valid'] and r['resources'] and r['cleanup'] for r in records),
                  complete_cost_accounting=all(r['billing'] for r in records), records=records,
                  comparison=dict(pairs=len(pairs), method_successes=sum(p['method'] == 1 for p in pairs),
                                  native_successes=sum(p['native'] == 1 for p in pairs),
                                  wins=sum(p['method'] > p['native'] for p in pairs),
                                  losses=sum(p['method'] < p['native'] for p in pairs), records=pairs))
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
                                         cwd=SOURCE, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                         start_new_session=True)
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
