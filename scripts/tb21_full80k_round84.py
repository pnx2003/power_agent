"""All89 fresh matched base/full-action-MH pairs, with80k native replies."""
import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tomllib

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_grounded_repair_round73 import write

TAG = 'round84_20261013'
SOURCE = ROOT/'artifacts'/('tb21_full80k_source_'+TAG)
MANIFEST = ROOT/'artifacts'/('tb21_full80k_manifest_'+TAG+'.json')
STATE = ROOT/'artifacts'/('tb21_full80k_queue_'+TAG+'.json')
REPORT = ROOT/'artifacts'/('tb21_full80k_analysis_'+TAG+'.json')
PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
TASKS = Path('/cpfs01/pnx/terminal-bench-2-1/tasks')
API = 'http://127.0.0.1:18600/v1'
NATIVE_PROOF = ROOT/'artifacts/full_action_native_local_round84_20261013.json'
WORKER_SCRIPT = SOURCE/'scripts/tb21_full80k_round84.py'
ARMS = ('base80k', 'full_semantic80k')
BOOKKEEPING_CEILING = 1_000_000_000
RECOVERY_HOOK = None


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    previous = json.loads((ROOT/'artifacts/tb21_full_base_manifest_round70_20261013.json').read_text())
    names = sorted(p.parent.name for p in TASKS.glob('*/task.toml'))
    assert names == sorted(previous['tasks']) and len(names) == 89
    shutil.copytree(ROOT/'power_agent', SOURCE/'power_agent', ignore=shutil.ignore_patterns('__pycache__'))
    (SOURCE/'scripts').mkdir()
    for file in ('tb21_full80k_round84.py', 'tb21_two_machine_round68.py',
            'tb21_grounded_repair_round73.py', 'tb21_registry_recovery_round63.py', 'shared_endpoint_actor_reservations.py'):
        shutil.copyfile(ROOT/'scripts'/file, SOURCE/'scripts'/file)
    driver = SOURCE/'scripts/tb21_two_machine_round68.py'
    driver.write_text(driver.read_text().replace(
        'from power_agent.tb21_completion_aware_round68 import CompletionAwareTB21Agent as TB21LocalSamplingAgent',
        'from power_agent.full_action_semantic_sampling_round84 import FullActionSemanticTB21Agent as TB21LocalSamplingAgent'))
    shutil.copyfile(ROOT/'artifacts/verified_public_recovery_memory_round77_20261013.json', SOURCE/'repair_memory.json')
    shutil.copyfile(Path(previous['source_snapshot'])/'compiled_training_experience.json', SOURCE/'compiled_training_experience.json')
    configs = ROOT/'artifacts'/('tb21_full80k_configs_'+TAG)
    configs.mkdir()
    trials = ROOT/'artifacts'/('tb21_full80k_trials_'+TAG)
    template = json.loads(Path(previous['rows'][0]['configuration']).read_text())
    rows = []
    specs = [('openssl-selfsigned-cert', arm, 'qualification', 2026108400) for arm in ARMS]
    specs += [(task, arm, 'full89', 2026106101) for task in names for arm in ARMS]
    for task, arm, stage, seed in specs:
        spec = tomllib.loads((TASKS/task/'task.toml').read_text())
        timeout = spec['agent']['timeout_sec']
        name = f'tb21-{arm}-{task}-local-seed{seed}-{TAG}'
        config = json.loads(json.dumps(template))
        config.update(task=dict(path=str(TASKS/task)), trial_name=name, trials_dir=str(trials))
        config['agent'].update(name='tb21-full80k-round84',
            import_path='power_agent.full_action_semantic_sampling_round84:FullActionSemanticTB21Agent',
            concurrency_group=name, override_timeout_sec=None)
        kwargs = config['agent']['kwargs']
        kwargs.update(experiment_arm=arm, api_base=API, sampling_seed=seed,
            repair_index_path=str(SOURCE/'repair_memory.json'),
            experience_index_path=str(SOURCE/'compiled_training_experience.json'),
            block_size=BOOKKEEPING_CEILING, total_token_limit=BOOKKEEPING_CEILING,
            max_turns=1_000_000, sampling_budget_sec=timeout,
            sampling_boundary_reserve_sec=min(90, timeout/10))
        kwargs['llm_kwargs'].update(max_tokens=80000, max_input_tokens=262144, request_timeout_sec=timeout,
            tokenizer_path='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B', native_generated_token_query=False)
        path = configs/(name+'.json')
        write(path, config)
        public = SOURCE/'task_public_inputs'/task
        if not public.exists():
            public.mkdir(parents=True)
            for file in ('task.toml', 'instruction.md'):
                shutil.copyfile(TASKS/task/file, public/file)
        rows.append(dict(name=name, task=task, arm=arm, seed=seed, stage=stage,
            endpoint=API, pool='full' if arm=='base80k' else 'validation',
            configuration=str(path), outcome=str(trials/name/'outcome.json'), phase='registered'))
    record = dict(tasks=names, arms=list(ARMS), rows=rows, source_snapshot=str(SOURCE),
        formal_trials=178, mechanical_qualifications=2, all89_registered_before_new_grades=True,
        new_base_required=True, old16384_trials_not_reused_as80k_controls=True,
        reply_cap=80000, cumulative_accounting_ceiling=BOOKKEEPING_CEILING,
        cumulative_ceiling_not_an_intended_budget=True, native_thought=True,
        artificial_thought_cap=None, fixed_MH_prefix_cap=None, fixed_MH_event_cap=None,
        proposal='Independent q0 full native reply including its thought',
        potential='Frozen same-model semantic compatibility of every parsed command; incomplete reply B0',
        target='q0(native reply)*exp(2B)', log_accept='min(0,2*(By-Bx))',
        experience_source='290 observational rerun-verified transitions from133 independent training tasks',
        task_resources_and_timeouts_original=True, same_task_seed_endpoint_for_both_arms=True,
        available_endpoint_at_registration=API, local_TP=4, per_endpoint_maximum=8,
        pool_limits=dict(full=4, validation=4), all_candidates_thought_and_score_inputs_accounted=True,
        hidden_grader_online=False, online_external_teacher_calls=0, Fable_calls=0,
        historical80000_means_per_reply_not_per_task=True,
        policy_differs_from_historical_plain_Terminus_controller=True,
        scope='Fresh matched complete89 evaluation; includes development tasks, not an independent untouched holdout.')
    write(MANIFEST, record)
    return record


async def trial(name):
    sys.path[:0] = [str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
    from scripts import tb21_two_machine_round68 as driver
    driver.SOURCE = SOURCE
    driver.MANIFEST = MANIFEST
    await driver.trial(name)


def official_score_valid(data):
    # The original agent time limit is an evaluated failure when the original
    # verifier still returned a grade; it is not an infrastructure failure.
    exception = data.get('original_exception')
    return (data.get('raw_reward') in (0, 1) and all(data.get(k)
        for k in ('actual_resources_verified', 'cleanup_complete',
                  'original_official_verifier', 'verifier_stdout_present'))
        and (exception is None or exception.get('exception_type') == 'AgentTimeoutError'))


def analyze():
    manifest = json.loads(MANIFEST.read_text())
    by = {}
    qualifications = []
    pending = []
    invalid = []
    for row in manifest['rows']:
        file = Path(row['outcome'])
        data = json.loads(file.read_text()) if file.exists() else {}
        if data.get('phase') != 'terminal':
            pending.append(dict(task=row['task'], arm=row['arm'], stage=row['stage'], phase=data.get('phase','registered')))
            continue
        if row['stage'] == 'qualification':
            qualifications.append(data)
        else:
            by[row['task'], row['arm']] = data

    def valid(data):
        return official_score_valid(data) and data.get('output_charge_verified')

    score_valid = official_score_valid

    report = dict(task_count=89, arms={}, paired={}, qualifications=qualifications,
        pending=pending, unscored_or_invalid=invalid, complete89_verified=False,
        method_exceeds_base_confirmed=False, reply_cap=80000,
        historical_scores_not_used_as_matched_controls=True, Fable_calls=0)
    for arm in ARMS:
        outcomes = [by[t,arm] for t in manifest['tasks'] if (t,arm) in by]
        good = [d for d in outcomes if valid(d)]
        events = [e for d in good for e in (d.get('actor_metadata')or{}).get('metadata',{}).get('tb21_round61',{}).get('local_prefix_records',[])]
        report['arms'][arm] = dict(completed=len(outcomes), verified=len(good),
            successes=sum(d['raw_reward']==1 for d in good), invalid=len(outcomes)-len(good),
            known_physical_output=sum(d.get('physical_RPC',{}).get('known_output_tokens',0) for d in outcomes),
            known_physical_input=sum(d.get('physical_RPC',{}).get('known_input_tokens',0) for d in outcomes),
            MH_updates=len(events), nonzero_B_differences=sum(e['primary_B']!=e['proposal_B'] for e in events))
        invalid.extend(dict(task=d['task'], arm=arm, raw_reward=d.get('raw_reward'),
            exception=d.get('original_exception'), resources=d.get('actual_resources_verified'),
            output_accounted=d.get('output_charge_verified'), cleanup=d.get('cleanup_complete')) for d in outcomes if not valid(d))
    pairs = [(t,by[t,'full_semantic80k'],by[t,'base80k']) for t in manifest['tasks']
        if (t,'full_semantic80k') in by and (t,'base80k') in by]
    pairs = [(t,a,b) for t,a,b in pairs if valid(a) and valid(b)]
    report['paired'] = dict(evaluable_pairs=len(pairs), tasks=[t for t,_,_ in pairs],
        wins=sum(a['raw_reward']>b['raw_reward'] for _,a,b in pairs),
        losses=sum(a['raw_reward']<b['raw_reward'] for _,a,b in pairs),
        method_successes=sum(a['raw_reward']==1 for _,a,_ in pairs),
        base_successes=sum(b['raw_reward']==1 for _,_,b in pairs), incomplete=len(pairs)!=89)
    report['complete89_verified'] = len(pairs)==89
    report['method_exceeds_base_confirmed'] = len(pairs)==89 and report['paired']['method_successes']>report['paired']['base_successes']
    official_pairs=[(t,by[t,'full_semantic80k'],by[t,'base80k']) for t in manifest['tasks']
        if (t,'full_semantic80k') in by and (t,'base80k') in by
        and score_valid(by[t,'full_semantic80k']) and score_valid(by[t,'base80k'])]
    report['official_score_pairs']=dict(evaluable_pairs=len(official_pairs),
        tasks=[t for t,_,_ in official_pairs],
        wins=sum(a['raw_reward']>b['raw_reward'] for _,a,b in official_pairs),
        losses=sum(a['raw_reward']<b['raw_reward'] for _,a,b in official_pairs),
        method_successes=sum(a['raw_reward']==1 for _,a,_ in official_pairs),
        base_successes=sum(b['raw_reward']==1 for _,_,b in official_pairs),
        paired_costs_closed=sum(valid(a) and valid(b) for _,a,b in official_pairs),
        complete89_scores=len(official_pairs)==89)
    report['complete89_score_verified']=len(official_pairs)==89
    report['cost_incomplete_scored_cells']=[dict(task=t,arm=arm,reward=d['raw_reward'],
        physical_RPC=d.get('physical_RPC')) for (t,arm),d in by.items()
        if score_valid(d) and not d.get('output_charge_verified')]
    report['graded_cells_not_retried_for_cost']=True
    retained = []
    for attempt in manifest.get('infrastructure_attempts', []):
        row = attempt['row']
        path = Path(row['outcome'])
        data = json.loads(path.read_text())
        retained.append(dict(task=row['task'], arm=row['arm'], outcome=str(path),
                             raw_reward=data.get('raw_reward'), physical_RPC=data.get('physical_RPC'),
                             output_charge_verified=data.get('output_charge_verified')))
    report['retained_infrastructure_attempts'] = retained
    report['physical_costs_including_retained_infrastructure_attempts'] = {
        arm: dict(
            known_output_tokens=report['arms'][arm]['known_physical_output'] + sum(
                (r.get('physical_RPC') or {}).get('known_output_tokens', 0)
                for r in retained if r['arm'] == arm),
            known_input_tokens=report['arms'][arm]['known_physical_input'] + sum(
                (r.get('physical_RPC') or {}).get('known_input_tokens', 0)
                for r in retained if r['arm'] == arm),
            retained_attempts=sum(r['arm'] == arm for r in retained))
        for arm in ARMS}
    write(REPORT, report)
    return report


def schedule(resume=False):
    if STATE.exists() and not resume:
        raise RuntimeError('Preserve existing full80k coordinator')
    manifest = json.loads(MANIFEST.read_text())
    rows = manifest['rows']
    if resume:
        saved = json.loads(STATE.read_text())
        if process_live(saved['pid']):
            raise RuntimeError('Existing coordinator is live')
        rows = saved['rows']
    state = dict(pid=os.getpid(), phase='waiting_native80k_proof', rows=rows)
    children = {}
    while True:
        for row in rows:
            if row['phase']=='driver_started' and not process_live(row['pid']):
                process = children.get(row['pid'])
                if process:
                    process.poll()
                row.update(phase='driver_terminal', exit_code=process.returncode if process else None)
        native_file = NATIVE_PROOF
        native = json.loads(native_file.read_text()) if native_file.exists() else {}
        if native.get('phase')=='terminal' and not native.get('passed'):
            state['phase'] = 'native80k_proof_failed'
            write(STATE,state)
            analyze()
            return
        if RECOVERY_HOOK is not None and RECOVERY_HOOK(manifest, rows):
            write(STATE, state)
            analyze()
        qualifiers = [r for r in rows if r['stage']=='qualification']
        done = [r for r in qualifiers if r['phase']=='driver_terminal']
        proof = [json.loads(Path(r['outcome']).read_text()) for r in done]
        if any(not (p.get('raw_reward') in (0,1) and all(p.get(k) for k in
                ('actual_resources_verified','output_charge_verified','cleanup_complete'))) for p in proof):
            state['phase'] = 'qualification_infrastructure_failure'
            write(STATE,state)
            analyze()
            return
        ready = len(done)==len(qualifiers)
        state['phase'] = 'full89_pairs_running' if ready else 'qualification_running' if native.get('passed') else 'waiting_native80k_proof'
        active = Counter(r['pool'] for r in rows if r['phase']=='driver_started')
        if native.get('passed'):
            for row in rows:
                if row['phase']!='registered' or active[row['pool']]>=4 or (not ready and row['stage']!='qualification'):
                    continue
                log = ROOT/'logs'/(row['name']+'.log')
                with log.open('x') as stream:
                    process = subprocess.Popen([PYTHON,str(WORKER_SCRIPT),'--trial',row['name']],
                        cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                row.update(phase='driver_started',pid=process.pid,log=str(log))
                children[process.pid]=process
                active[row['pool']]+=1
        write(STATE,state)
        report = analyze()
        if all(r['phase']=='driver_terminal' for r in rows):
            state['phase'] = ('terminal_full89_verified' if report['complete89_verified'] else
                'terminal_full89_scored_cost_partial' if report['complete89_score_verified'] else
                'terminal_with_unscored_or_invalid_cells')
            write(STATE,state)
            return
        time.sleep(15)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--schedule',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--trial')
    parser.add_argument('--analyze',action='store_true')
    args=parser.parse_args()
    if args.prepare:
        print(json.dumps(dict(registered=len(prepare()['rows']),formal_trials=178,reply_cap=80000)))
    elif args.schedule or args.resume:
        schedule(resume=args.resume)
    elif args.trial:
        asyncio.run(trial(args.trial))
    elif args.analyze:
        print(json.dumps(analyze()))
