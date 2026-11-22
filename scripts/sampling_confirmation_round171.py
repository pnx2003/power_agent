"""Prospective confirmation, gated on the full registered development screen."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_full80k_round84 import official_score_valid
from scripts.tb21_grounded_repair_round73 import write

ART = ROOT / 'artifacts'
TAG = 'qwen35_sampling_confirmation_round171_20261016'
SOURCE = ART / ('tb21_source_' + TAG)
MANIFEST = ART / ('tb21_manifest_' + TAG + '.json')
QUEUE = ART / ('tb21_queue_' + TAG + '.json')
REPORT = ART / ('tb21_analysis_' + TAG + '.json')
STATE = ART / 'sampling_confirmation_pipeline_round171_20261016.json'
PROTOCOL = ART / 'sampling_confirmation_protocol_round170_20261016.json'
SCREEN = 'qwen35_two_endpoint_sampling_round162_20261016'
PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'


def choose_candidate(analysis, tasks):
    if not analysis.get('complete'):
        return None
    scores = {}
    for arm in ['native_stats', 'code_recipe', 'general_recipe', 'feedback_recipe']:
        rows = [r for r in analysis['records'] if r['arm'] == arm and r['valid']]
        if len(rows) != len(tasks) or {r['task'] for r in rows} != set(tasks):
            raise ValueError('Candidate selection requires every arm on the entire registered task set')
        scores[arm] = sum(r['reward'] == 1 for r in rows)
    eligible = [arm for arm in ['code_recipe', 'general_recipe', 'feedback_recipe']
                if scores[arm] > scores['native_stats'] and
                (arm == 'code_recipe' or scores[arm] >= scores['code_recipe']) and
                (arm != 'feedback_recipe' or scores[arm] > scores['code_recipe'])]
    return max(eligible, key=lambda arm: scores[arm]) if eligible else None


def invariant_candidate(analysis, tasks):
    """Existing selector, conservatively valid for every missing-label assignment."""
    arms = ['code_recipe', 'general_recipe', 'feedback_recipe']
    bounds = {}
    for arm in ['native_stats'] + arms:
        rows = [r for r in analysis['records'] if r['arm'] == arm]
        if len(rows) != len(tasks) or {r['task'] for r in rows} != set(tasks):
            raise ValueError('Missing-label bounds still require the full common task cohort')
        lower = sum(r['reward'] == 1 for r in rows if r['valid'])
        missing = [r['task'] for r in rows if not r['valid']]
        bounds[arm] = dict(lower=lower, upper=lower+len(missing), missing_tasks=missing)
    n, c = bounds['native_stats'], bounds['code_recipe']
    possible = dict(code_recipe=c['upper'] > n['lower'],
                    general_recipe=bounds['general_recipe']['upper'] > n['lower'] and bounds['general_recipe']['upper'] >= c['lower'],
                    feedback_recipe=bounds['feedback_recipe']['upper'] > max(n['lower'], c['lower']))
    for rank, arm in enumerate(arms):
        b = bounds[arm]
        always_eligible = (b['lower'] > n['upper'] and
            (arm == 'code_recipe' or b['lower'] >= c['upper']) and
            (arm != 'feedback_recipe' or b['lower'] > c['upper']))
        dominates = all(b['lower'] >= bounds[other]['upper'] + int(other_rank < rank)
                        for other_rank, other in enumerate(arms) if other != arm)
        if always_eligible and dominates:
            return dict(status='invariant_candidate', candidate=arm, bounds=bounds)
    return dict(status='invariant_no_candidate' if not any(possible.values()) else 'unresolved_missing_scores',
                candidate=None, bounds=bounds)


def paired_summary(records, candidate, reference, final=False):
    pairs = []
    for task in sorted({r['task'] for r in records}):
        by_arm = {r['arm']: r for r in records if r['task'] == task and r['valid']}
        if candidate in by_arm and reference in by_arm:
            left, right = by_arm[candidate], by_arm[reference]
            pairs.append(dict(task=task, endpoint=left['endpoint'], difference=left['reward']-right['reward'],
                              candidate=left['reward'], reference=right['reward']))
    wins = sum(p['difference'] > 0 for p in pairs)
    losses = sum(p['difference'] < 0 for p in pairs)
    n = len(pairs)
    pvalue = min(1., 2*sum(math.comb(wins+losses, k) for k in range(min(wins, losses)+1))/2**(wins+losses)) if wins+losses else 1.
    by_endpoint = {}
    for endpoint in sorted({p['endpoint'] for p in pairs}):
        items = [p for p in pairs if p['endpoint'] == endpoint]
        by_endpoint[endpoint] = dict(pairs=len(items), wins=sum(p['difference'] > 0 for p in items),
                                     losses=sum(p['difference'] < 0 for p in items),
                                     net_successes=sum(p['difference'] for p in items))
    interval = None
    if final and pairs:
        rng = random.Random(2026106101)
        groups = [[p['difference'] for p in pairs if p['endpoint'] == endpoint] for endpoint in by_endpoint]
        boot = sorted(sum(sum(rng.choices(group, k=len(group))) for group in groups)/n for _ in range(20000))
        interval = [boot[500], boot[19499]]
    return dict(pairs=n, candidate_successes=sum(p['candidate'] == 1 for p in pairs),
                reference_successes=sum(p['reference'] == 1 for p in pairs), wins=wins, losses=losses,
                net_successes=wins-losses, difference=(wins-losses)/n if n else None,
                exact_pvalue=pvalue, task_bootstrap_95=interval, by_endpoint=by_endpoint, records=pairs)


def adverse_paired_summary(records, candidate, reference, final=False):
    """All task pairs, minimizing each unknown candidate-reference difference.

    Original rewards remain None. These synthetic endpoints are mathematical
    bounds only. For positive net effect, exact McNemar and the fixed-index
    bootstrap lower bound are monotone as any task difference improves.
    """
    bounded = []
    missing = []
    for task in sorted({r['task'] for r in records}):
        items = {r['arm']: r for r in records if r['task'] == task}
        left, right = items[candidate], items[reference]
        for row, value in [(left, left['reward'] if left['valid'] else 0),
                           (right, right['reward'] if right['valid'] else 1)]:
            bounded.append(dict(row, valid=True, reward=value))
        if not left['valid'] or not right['valid']:
            missing.append(task)
    result = paired_summary(bounded, candidate, reference, final)
    result['bound_evaluation_only'] = True
    result['unknown_pair_tasks'] = missing
    result['records'] = [dict(task=p['task'], endpoint=p['endpoint'],
        candidate_lower=p['candidate'], reference_upper=p['reference'],
        worst_difference=p['difference'], has_unknown_grade=p['task'] in missing) for p in result['records']]
    return result


def prepare(candidate, screen_analysis, selection=None):
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text())
        assert manifest['candidate'] == candidate
        return manifest
    from harbor.models.trial.config import TrialConfig
    protocol = json.loads(PROTOCOL.read_text())
    development = json.loads((ART / ('tb21_manifest_' + SCREEN + '.json')).read_text())
    original = json.loads((ART / 'tb21_manifest_qwen35_prefix_native_baseline_round129_20261016.json').read_text())
    shutil.copytree(development['source_snapshot'], SOURCE, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(Path(__file__), SOURCE / 'scripts' / Path(__file__).name)
    shutil.copyfile(ROOT / 'power_agent/publication_trace_round186.py',
                    SOURCE / 'power_agent/publication_trace_round186.py')
    arms = list(dict.fromkeys([candidate, 'native_stats', 'code_recipe']))
    configs = ART / ('tb21_configs_' + TAG)
    configs.mkdir(exist_ok=True)
    rows = []
    for index, item in enumerate(protocol['endpoint_assignment']):
        task, endpoint = item['task'], item['endpoint']
        old = next(r for r in original['rows'] if r['task'] == task)
        order = arms[index % len(arms):] + arms[:index % len(arms)]
        for arm in order:
            config = json.loads(Path(old['configuration']).read_text())
            implementation = next(r for r in development['rows'] if r['arm'] == arm)
            implementation_config = json.loads(Path(implementation['configuration']).read_text())
            name = f'tb21-{arm}-{task}-{TAG}'
            config.update(trial_name=name, trials_dir=str(ART / ('tb21_trials_' + TAG)))
            config['agent'].update(name='prospective-'+arm, concurrency_group=name,
                                   import_path=implementation_config['agent']['import_path'])
            config['agent']['kwargs'].update(experiment_arm=arm, api_base=endpoint,
                repair_index_path=str(SOURCE / 'repair_memory.json'),
                experience_index_path=str(SOURCE / 'compiled_training_experience.json'))
            assert config['agent']['kwargs']['llm_kwargs']['max_tokens'] == 80000
            TrialConfig.model_validate(config)
            path = configs / (name+'.json')
            write(path, config)
            rows.append(dict(name=name, task=task, arm=arm, endpoint=endpoint, seed=old['seed'],
                pool='sampling-confirmation', stage='prospective67', configuration=str(path),
                outcome=str(Path(config['trials_dir'])/name/'outcome.json'),
                archive_ready_file=old.get('archive_ready_file'), phase='registered'))
    manifest = dict(registered_at=datetime.now(timezone.utc).isoformat(), candidate=candidate,
        arms=arms, tasks=protocol['tasks'], rows=rows, source_snapshot=str(SOURCE),
        chosen_from_complete_development=screen_analysis['complete'], development_analysis=screen_analysis,
        selection_evidence=selection,
        protocol=str(PROTOCOL), max_actors_per_endpoint=4, original_resources_and_timeouts=True,
        reply_cap=80000, confirmation_model_calls_at_registration=0,
        publication_trace='Final full JSON once after recorded-only replay; original live sampling events and policy files preserved.',
        bootstrap=dict(resamples=20000, seed=2026106101, endpoint_stratified=True),
        scope='Disjoint prospective67 tasks, with historical benchmark exposure disclosed. Fresh simultaneous controls; no online official-grade selection.')
    write(MANIFEST, manifest)
    return manifest


def analyze():
    manifest = json.loads(MANIFEST.read_text())
    records = []
    for row in manifest['rows']:
        path = Path(row['outcome'])
        outcome = json.loads(path.read_text()) if path.exists() else {}
        records.append(dict(task=row['task'], arm=row['arm'], endpoint=row['endpoint'], outcome=str(path),
            valid=official_score_valid(outcome), reward=outcome.get('raw_reward'),
            resources=outcome.get('actual_resources_verified', False), cleanup=outcome.get('cleanup_complete', False),
            billing=outcome.get('output_charge_verified', False), phase=outcome.get('phase', 'pending'),
            physical_RPC=outcome.get('physical_RPC')))
    complete = all(r['valid'] and r['resources'] and r['cleanup'] for r in records)
    attempts_complete = all(r['phase'] == 'terminal' and r['resources'] and r['cleanup'] for r in records)
    missing = [r for r in records if not r['valid']]
    missing_are_timeouts = attempts_complete and all(
        (json.loads(Path(r['outcome']).read_text()).get('original_exception') or {}).get('exception_type') == 'VerifierTimeoutError'
        for r in missing)
    finalizable = complete or missing_are_timeouts
    candidate = manifest['candidate']
    comparisons = {reference: paired_summary(records, candidate, reference, complete)
                   for reference in manifest['arms'] if reference != candidate}
    conservative = {reference: adverse_paired_summary(records, candidate, reference, finalizable)
                    for reference in manifest['arms'] if reference != candidate} if attempts_complete else {}
    evidence = comparisons if complete else conservative
    def passes(summary):
        return (summary['net_successes'] > 0 and summary['exact_pvalue'] < .05
                and summary['task_bootstrap_95'] is not None and summary['task_bootstrap_95'][0] > 0
                and all(x['net_successes'] >= 0 for x in summary['by_endpoint'].values()))
    meets = finalizable and passes(evidence['native_stats']) and (candidate == 'code_recipe' or passes(evidence['code_recipe']))
    costs = {k:sum((r['physical_RPC'] or {}).get(k, 0) for r in records)
             for k in ['requests','responses','known_input_tokens','known_output_tokens']}
    result = dict(at=datetime.now(timezone.utc).isoformat(), planned=len(records), valid=sum(r['valid'] for r in records),
        candidate=candidate, complete=complete, comparisons=comparisons, records=records, costs=costs,
        attempts_complete=attempts_complete, evidence_finalizable=finalizable,
        conservative_comparisons=conservative, unresolved_official_grades=len(missing),
        evidence_mode='complete_official_scores' if complete else 'adverse_missing_grade_bound' if finalizable else 'incomplete',
        complete_cost_accounting=all(r['billing'] for r in records),
        unknown_final_usage_requests=costs['requests']-costs['responses'],
        registered_statistical_criteria_met=meets, task_gain_proven=False,
        scope='Even if statistical criteria pass, final goal completion needs source/wire/official outcomes and resource audit. Partial results cannot trigger early success.')
    write(REPORT, result)
    return result


def endpoints_ready(manifest):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    readiness = {}
    for endpoint in {r['endpoint'] for r in manifest['rows']}:
        try:
            with opener.open(endpoint.removesuffix('/v1')+'/get_model_info', timeout=6) as response:
                info = json.load(response)
            with opener.open(endpoint.removesuffix('/v1')+'/get_server_info', timeout=6) as response:
                runtime = json.load(response)
            config = runtime.get('internal_states', [runtime])[0]
            readiness[endpoint] = (info['model_path'] == '/cpfs01/models/Qwen/Qwen3.5-35B-A3B'
                and config.get('tp_size') == 8 and config.get('context_length') == 262144
                and config.get('sampling_backend') == 'flashinfer')
        except (OSError, ValueError):
            readiness[endpoint] = False
    return readiness


def schedule(resume=False):
    if STATE.exists():
        old = json.loads(STATE.read_text())
        if process_live(old.get('pid')):
            raise RuntimeError('Confirmation pipeline already live')
    state = dict(pid=os.getpid(), phase='waiting_complete_development', at=datetime.now(timezone.utc).isoformat())
    while not MANIFEST.exists():
        analysis = json.loads((ART / ('tb21_analysis_'+SCREEN+'.json')).read_text())
        audit = json.loads((ART / ('sampling_mechanism_audit_'+SCREEN+'.json')).read_text())
        state.update(at=datetime.now(timezone.utc).isoformat(), development_valid=analysis['valid'], development_planned=64)
        write(STATE, state)
        settled = all(r['phase'] == 'terminal' and r['resources'] and r['cleanup'] for r in analysis['records'])
        if settled and audit['terminal_checked'] == 64:
            if not audit['all_checked_consistent']:
                state['phase'] = 'development_mechanism_review_required'
                write(STATE, state)
                return
            tasks = json.loads((ART / ('tb21_manifest_'+SCREEN+'.json')).read_text())['tasks']
            if analysis['complete']:
                candidate = choose_candidate(analysis, tasks)
                selection = dict(status='complete_official_scores', candidate=candidate)
            else:
                missing = [r for r in analysis['records'] if not r['valid']]
                outcomes = [json.loads(Path(r['outcome']).read_text()) for r in missing]
                if any((o.get('original_exception') or {}).get('exception_type') != 'VerifierTimeoutError' for o in outcomes):
                    state.update(phase='development_missing_scores_need_review', missing=missing)
                    write(STATE, state)
                    return
                selection = invariant_candidate(analysis, tasks)
                candidate = selection['candidate']
            state['selection_evidence'] = selection
            if selection['status'] == 'unresolved_missing_scores':
                state['phase'] = 'development_missing_scores_unresolved'
                write(STATE, state)
                return
            if candidate is None:
                state['phase'] = 'no_eligible_candidate_continue_development'
                write(STATE, state)
                return
            prepare(candidate, analysis, selection)
            break
        time.sleep(30)
    manifest = json.loads(MANIFEST.read_text())
    if QUEUE.exists():
        queue = json.loads(QUEUE.read_text())
        assert resume and not process_live(queue['pid'])
    else:
        queue = dict(rows=manifest['rows'])
    queue.update(pid=os.getpid(), phase='running_prospective_confirmation')
    while True:
        for row in queue['rows']:
            if row['phase'] == 'driver_started' and not process_live(row['pid']):
                row['phase'] = 'driver_terminal'
        ready = endpoints_ready(manifest)
        for endpoint in sorted({r['endpoint'] for r in queue['rows']}):
            active = sum(r['phase'] == 'driver_started' and r['endpoint'] == endpoint for r in queue['rows'])
            for row in queue['rows']:
                if active >= 4 or not ready.get(endpoint):
                    break
                if row['endpoint'] != endpoint or row['phase'] != 'registered':
                    continue
                if row.get('archive_ready_file') and not Path(row['archive_ready_file']).exists():
                    continue
                with (ROOT/'logs'/(row['name']+'.log')).open('x') as stream:
                    child = subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--trial',row['name']],
                        cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                row.update(phase='driver_started',pid=child.pid)
                active += 1
        queue.update(at=datetime.now(timezone.utc).isoformat(), endpoints_ready=ready)
        write(QUEUE, queue)
        result = analyze()
        state.update(at=queue['at'],phase='confirming' if all(ready.values()) else 'waiting_same_model_endpoint',
                     candidate=manifest['candidate'],valid=result['valid'],planned=result['planned'])
        write(STATE, state)
        if all(r['phase'] == 'driver_terminal' for r in queue['rows']):
            queue['phase'] = 'terminal'
            state['phase'] = 'confirmation_finished_pending_goal_audit' if result['evidence_finalizable'] else 'confirmation_terminal_with_missing_scores'
            write(QUEUE, queue)
            write(STATE, state)
            return
        time.sleep(30)


async def trial(name):
    sys.path[:0] = [str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
    from power_agent.publication_trace_round186 import install_final_only_publication_dump
    install_final_only_publication_dump()
    from scripts import tb21_two_machine_round68 as driver
    driver.SOURCE, driver.MANIFEST = SOURCE, MANIFEST
    await driver.trial(name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--schedule', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--analyze', action='store_true')
    parser.add_argument('--trial')
    args = parser.parse_args()
    if args.schedule or args.resume:
        schedule(args.resume)
    elif args.analyze:
        print(json.dumps(analyze(), indent=2))
    elif args.trial:
        asyncio.run(trial(args.trial))
