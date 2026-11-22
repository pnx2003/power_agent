"""Fixed-seed development screen of three different local Qwen3.5 methods."""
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
from scripts.tb21_grounded_repair_round73 import write
from scripts.tb21_full80k_round84 import official_score_valid

TAG = 'qwen35_distinct_methods_round106_20261015'
SOURCE = ROOT / 'artifacts' / ('tb21_source_' + TAG)
MANIFEST = ROOT / 'artifacts' / ('tb21_manifest_' + TAG + '.json')
QUEUE = ROOT / 'artifacts' / ('tb21_queue_' + TAG + '.json')
REPORT = ROOT / 'artifacts' / ('tb21_analysis_' + TAG + '.json')
PROOF = ROOT / 'artifacts' / ('tb21_native_' + TAG + '.json')
PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
ARMS = ('experience_prompt', 'task_best2', 'delivery_check')
TASKS = ['code-from-image', 'extract-elf', 'model-extraction-relu-logits', 'multi-source-data-merger',
         'git-multibranch', 'pytorch-model-recovery', 'sqlite-db-truncate', 'portfolio-optimization',
         'fix-git', 'modernize-scientific-stack', 'pypi-server', 'nginx-request-logging',
         'mailman', 'path-tracing', 'regex-chess', 'query-optimize']
SEED = 2026106101
_TERMINAL = {}


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    previous = json.loads((ROOT / 'artifacts/tb21_full80k_manifest_qwen35_round90_20261014.json').read_text())
    shutil.copytree(previous['source_snapshot'], SOURCE, ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['tb21_distinct_methods_round106.py', 'verify_distinct_methods_round106.py']:
        shutil.copyfile(ROOT / 'scripts' / name, SOURCE / 'scripts' / name)
    shutil.copyfile(ROOT / 'power_agent/distinct_methods_round106.py', SOURCE / 'power_agent/distinct_methods_round106.py')
    driver = SOURCE / 'scripts/tb21_two_machine_round68.py'
    driver.write_text(driver.read_text().replace(
        'from power_agent.full_action_semantic_sampling_round84 import FullActionSemanticTB21Agent as TB21LocalSamplingAgent',
        'from power_agent.distinct_methods_round106 import DistinctMethodsAgent as TB21LocalSamplingAgent'))
    rows = []
    configs = ROOT / 'artifacts' / ('tb21_configs_' + TAG)
    configs.mkdir()
    from harbor.models.trial.config import TrialConfig
    specs = [('openssl-selfsigned-cert', arm, 'qualification') for arm in ARMS]
    specs += [(task, arm, 'screen16') for task in TASKS for arm in ARMS]
    for task, arm, stage in specs:
        old = next(r for r in previous['rows'] if r['task'] == task and r['arm'] == 'base80k' and r['stage'] == 'full89')
        config = json.loads(Path(old['configuration']).read_text())
        name = f'tb21-{arm}-{task}-{TAG}'
        config.update(trial_name=name, trials_dir=str(ROOT / 'artifacts' / ('tb21_trials_' + TAG)))
        config['agent'].update(name='tb21-distinct-methods-round106', concurrency_group=name,
                               import_path='power_agent.distinct_methods_round106:DistinctMethodsAgent')
        kwargs = config['agent']['kwargs']
        kwargs.update(experiment_arm=arm, sampling_seed=SEED,
                      repair_index_path=str(SOURCE / 'repair_memory.json'),
                      experience_index_path=str(SOURCE / 'compiled_training_experience.json'))
        assert kwargs['llm_kwargs']['max_tokens'] == 80000
        assert kwargs['api_base'] == 'http://127.0.0.1:18610/v1'
        assert config['agent']['override_timeout_sec'] is None
        TrialConfig.model_validate(config)
        path = configs / (name + '.json')
        write(path, config)
        rows.append(dict(name=name, task=task, arm=arm, seed=SEED, stage=stage, pool=arm,
                         endpoint=kwargs['api_base'], configuration=str(path),
                         outcome=str(Path(config['trials_dir']) / name / 'outcome.json'), phase='registered'))
    manifest = dict(registered_at=datetime.now(timezone.utc).isoformat(), tasks=TASKS, arms=list(ARMS),
                    seed=SEED, reply_cap=80000, rows=rows, source_snapshot=str(SOURCE),
                    pool_limits={a: 4 for a in ARMS}, global_actor_limit=8, TP=8,
                    method_definitions=dict(
                        experience_prompt='Top3 distinct-task frozen recovery examples by instruction/public feedback overlap, injected into a single native generation; no MH or critic.',
                        task_best2='Two native q0 full-reply candidates; score full commands and completion flag against full task and last6000 public characters; choose higher score, primary on ties; no MH.',
                        delivery_check='Single native generation with a persistent task-delivery self-check reminder, reinforced at completion confirmation; no critic or MH.'),
                    controls='Existing seed2026106101 TP8 outcomes from round90 base and original method; no repeated-seed control jobs.',
                    limitations='Tasks selected after observing round90 outcomes: four method wins, four losses, four joint successes and four joint failures. Development screen, not untouched validation or simultaneous controls.',
                    original_task_resources_images_timeouts=True, hidden_tests_used_online=False,
                    formal_trials=48, mechanical_qualifications=3, old_second_seed_stopped=True)
    references = json.loads((ROOT / 'artifacts/qwen35_trajectory_final_round90_20261015.json').read_text())
    manifest['references'] = [{k: p[k] for k in ('task', 'method_reward', 'base_reward', 'method_outcome', 'base_outcome')}
                              for p in references['pairs'] if p['task'] in TASKS]
    assert len(manifest['references']) == 16
    write(MANIFEST, manifest)
    return manifest


def compact(row):
    if row['name'] in _TERMINAL:
        return _TERMINAL[row['name']]
    p = Path(row['outcome'])
    if not p.exists():
        return None
    data = json.loads(p.read_text())
    if data.get('phase') != 'terminal':
        return None
    meta = (data.get('actor_metadata') or {}).get('metadata', {}).get('distinct_methods_round106', {})
    result = dict(task=row['task'], arm=row['arm'], raw_reward=data.get('raw_reward'),
                  score_valid=official_score_valid(data), costs_complete=data.get('output_charge_verified'),
                  cleanup=data.get('cleanup_complete'), resources=data.get('actual_resources_verified'),
                  physical_RPC=data.get('physical_RPC'), exception=data.get('original_exception'),
                  driver_exception=data.get('driver_exception'), outcome=str(p),
                  selections=len(meta.get('selection_records', [])),
                  proposals_chosen=sum(e['choose_proposal'] for e in meta.get('selection_records', [])),
                  guided_states=sum(s['guidance_chars'] > 0 for s in meta.get('state_records', [])))
    _TERMINAL[row['name']] = result
    return result


def analyze(manifest):
    report = dict(at=datetime.now(timezone.utc).isoformat(), arms={}, qualifications=[],
                  methods=manifest['method_definitions'], limitations=manifest['limitations'])
    for row in manifest['rows']:
        if row['stage'] == 'qualification' and (record := compact(row)):
            report['qualifications'].append(record)
    refs = {r['task']: r for r in manifest['references']}
    for arm in ARMS:
        completed = [compact(r) for r in manifest['rows'] if r['stage'] == 'screen16' and r['arm'] == arm]
        completed = [r for r in completed if r]
        valid = [r for r in completed if r['score_valid']]
        pairs = [(r, refs[r['task']]) for r in valid]
        report['arms'][arm] = dict(completed=len(completed), scored=len(valid), successes=sum(r['raw_reward'] == 1 for r in valid),
                                  base_reference_successes=sum(ref['base_reward'] == 1 for _, ref in pairs),
                                  old_method_reference_successes=sum(ref['method_reward'] == 1 for _, ref in pairs),
                                  wins_vs_base=sum(r['raw_reward'] > ref['base_reward'] for r, ref in pairs),
                                  losses_vs_base=sum(r['raw_reward'] < ref['base_reward'] for r, ref in pairs),
                                  costs_complete=sum(bool(r['costs_complete']) for r in completed), trials=completed)
    write(REPORT, report)
    return report


def schedule(resume=False):
    manifest = json.loads(MANIFEST.read_text())
    if QUEUE.exists():
        saved = json.loads(QUEUE.read_text())
        if not resume or process_live(saved['pid']):
            raise RuntimeError('Preserve an existing coordinator queue.')
        rows = saved['rows']
    else:
        rows = json.loads(json.dumps(manifest['rows']))
    state = dict(pid=os.getpid(), phase='waiting_native_probe', rows=rows)
    while True:
        for row in rows:
            if row['phase'] == 'driver_started' and not process_live(row['pid']):
                row['phase'] = 'driver_terminal'
        from scripts.refill_zero_call_images_round98 import recover
        recover(sys.modules[__name__], manifest, rows)
        proof = json.loads(PROOF.read_text()) if PROOF.exists() else {}
        done_quals = [compact(r) for r in rows if r['stage'] == 'qualification' and r['phase'] == 'driver_terminal']
        if proof.get('phase') == 'terminal' and not proof.get('passed'):
            state['phase'] = 'native_probe_failed'
            write(QUEUE, state)
            return
        if any(not q or not all(q[k] for k in ('costs_complete', 'cleanup', 'resources', 'score_valid')) for q in done_quals):
            state['phase'] = 'qualification_infrastructure_failure'
            write(QUEUE, state)
            analyze(manifest)
            return
        ready = len(done_quals) == len(ARMS)
        active = Counter(r['arm'] for r in rows if r['phase'] == 'driver_started')
        if proof.get('passed'):
            state['phase'] = 'screen16_running' if ready else 'qualification_running'
            for row in rows:
                if row['phase'] != 'registered' or active[row['arm']] >= 4 or sum(active.values()) >= 8:
                    continue
                if not ready and row['stage'] != 'qualification':
                    continue
                log = ROOT / 'logs' / (row['name'] + '.log')
                with log.open('x') as stream:
                    child = subprocess.Popen([PYTHON, str(SOURCE / 'scripts/tb21_distinct_methods_round106.py'), '--trial', row['name']],
                                             cwd=SOURCE, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                row.update(pid=child.pid, phase='driver_started')
                active[row['arm']] += 1
        write(QUEUE, state)
        analyze(manifest)
        if all(r['phase'] == 'driver_terminal' for r in rows):
            state['phase'] = 'screen16_terminal'
            write(QUEUE, state)
            return
        time.sleep(15)


async def trial(name):
    sys.path[:0] = [str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
    from scripts import tb21_two_machine_round68 as driver
    driver.SOURCE, driver.MANIFEST = SOURCE, MANIFEST
    await driver.trial(name)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--schedule', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--trial')
    args = p.parse_args()
    if args.prepare:
        print(json.dumps(dict(registered=len(prepare()['rows']), methods=list(ARMS), seed=SEED)))
    elif args.schedule or args.resume:
        schedule(resume=args.resume)
    elif args.trial:
        asyncio.run(trial(args.trial))
