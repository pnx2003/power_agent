"""Read existing fixed8 files and /proc only; never launch a trial or client."""
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import re

ROOT = Path('/cpfs01/pnx/power_agent')
QUEUE = ROOT / 'artifacts/online_pair_judge_fixed8_actual_queue_round32_20261012'
SOURCE = ROOT / 'artifacts/online_pair_judge_late_preaction_source_round32_20261012'


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def read_rows(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(errors='replace').splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # A currently appended partial line is not a completed event.
    return rows


def official_helper():
    # Execute only the existing two pure file-reading verifier functions.
    source = ROOT / 'scripts/single_tail_fair_budget_support.py'
    tree = ast.parse(source.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in ('_task_2a1_missing_readiness_signal', 'official_verifier_evidence')]
    namespace = dict(Path=Path, json=json, re=re)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['official_verifier_evidence']


def proc_evidence(pid, expected):
    path = Path('/proc') / str(pid)
    try:
        argv = (path / 'cmdline').read_bytes().decode().strip('\0').split('\0')
        status = (path / 'status').read_text()
    except (FileNotFoundError, ProcessLookupError):
        return dict(pid=pid, proc_present=False, live_matching_child=False)
    state = next((x.split(':', 1)[1].strip() for x in status.splitlines()
                  if x.startswith('State:')), None)
    return dict(pid=pid, proc_present=True, state=state, argv=argv,
                live_matching_child=argv == expected and not str(state).startswith('Z'))


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def usage_from_ledger(rows, finalized):
    responses = [r for r in rows if r.get('event') == 'response_received']
    requests = sum(r.get('event') == 'request_started' for r in rows)
    result = dict(requests=requests, responses=len(responses),
                  requests_without_retained_response=requests-len(responses), USD=None,
                  USD_scope='Provider and VM USD are unreported, not zero.')
    for name, key in [('input', 'prompt_tokens'), ('output', 'completion_tokens'), ('cache', 'cached_tokens')]:
        values = []
        for row in responses:
            raw = row.get('raw_usage') or {}
            value = ((raw.get('prompt_tokens_details') or {}).get('cached_tokens')
                     if name == 'cache' and row.get('usage_source') == 'openai.usage'
                     else raw.get(key))
            values.append(value)
        known = [x for x in values if integer(x)]
        complete = finalized and requests == len(responses) == len(known)
        result[name] = dict(known_subtotal=sum(known), known_response_count=len(known),
                            unknown_response_count=len(responses)-len(known),
                            complete=complete, total=sum(known) if complete else None)
    return result


def observe():
    queue = read_json(QUEUE / 'owned_queue.json')
    manifest = read_json(SOURCE / 'driver-manifest.json')
    base_manifest_path = ROOT / 'artifacts/single_tail_q36_source_round26_20261012/driver-manifest.json'
    base_manifest = read_json(base_manifest_path)
    all_trials = manifest['trials']
    children = {r['name']: r for r in queue['children']}
    verifier = official_helper()
    cases = []
    for item in all_trials:
        child = children[item['name']]
        configuration = read_json(Path(item['configuration']))
        directory = Path(child['trial_directory'])
        outcome = read_json(directory / 'single-tail-outcome.json')
        result = read_json(directory / 'result.json')
        progress = read_json(directory / 'native_preparation_progress.json')
        logpath = directory / 'trial.log'
        log = logpath.read_text(errors='replace') if logpath.exists() else ''
        events = read_rows(directory / 'agent/cumulative_mcmc_events.jsonl')
        rpc = read_rows(directory / 'single-tail-rpc-usage.jsonl')
        evidence = verifier(directory)
        rewardpath = directory / 'verifier/reward.txt'
        raw_reward = None
        if rewardpath.exists():
            try:
                raw_reward = float(rewardpath.read_text().strip())
            except ValueError:
                pass
        finalized = bool(result.get('finished_at')) and outcome.get('phase') == 'native_trial_finalized'
        late = [r for r in events if r.get('event', '').startswith('late_preaction_')
                or r.get('event') == 'online_pair_judge_domain_frozen']
        selections = []
        for event in late:
            if event.get('event') != 'late_preaction_selection':
                continue
            zero_accept = event['log_uniform'] < 0
            selections.append(dict(actual_accepted=event['accepted'],
                pair_preferences=event.get('local_potentials'),
                log_acceptance_ratio=event.get('log_acceptance_ratio'),
                log_uniform=event['log_uniform'],
                zero_preference_same_pool_accepted=zero_accept,
                choice_differs=event['accepted'] != zero_accept,
                reference_reward=None,
                scope='Choice-only reference on the same realized paid pair and uniform draw; no counterfactual task reward.'))
        judge = (outcome.get('paid_actor_record') or {}).get('late_preaction', {}).get('online_pair_judge_records', [])
        late_record = (outcome.get('paid_actor_record') or {}).get('late_preaction', {})
        base_item = next(r for r in base_manifest['trials']
                         if r['task'] == item['task'] and r['arm'] == 'full_guide')
        base_config = read_json(Path(base_item['configuration']))
        base_dir = Path(base_config['trials_dir']) / base_config['trial_name']
        base_outcome = read_json(base_dir / 'single-tail-outcome.json')
        base_evidence = verifier(base_dir)
        base_reward_file = base_dir / 'verifier/reward.txt'
        base_reward = float(base_reward_file.read_text().strip()) if base_reward_file.exists() else None
        valid_reward = raw_reward if finalized and evidence['valid'] else None
        base_valid_reward = base_reward if base_evidence['valid'] else None
        exception = result.get('exception_info') or outcome.get('original_exception')
        cases.append(dict(task=item['task'], name=item['name'], trial_directory=str(directory),
            actual_outcome_path=str(directory/'single-tail-outcome.json'),
            chooser_configuration=dict(sampling_seed=configuration['agent']['kwargs'].get('sampling_seed'),
                separate_selection_seed_present='selection_seed' in configuration['agent']['kwargs'],
                pair_judge_presentation_seed=configuration['agent']['kwargs'].get('pair_judge_presentation_seed')),
            proc=proc_evidence(child['pid'], child['argv']), outcome_phase=outcome.get('phase'),
            actual_setup=dict(trial_config_present=(directory/'config.json').exists(),
                VM_session_observed=bool(progress.get('vm_session')) or '[agentbay] session=s-' in log,
                docker_ready='DOCKER_DAEMON_READY' in log,
                latest_native_progress=progress, environment_setup=result.get('environment_setup'),
                agent_setup=result.get('agent_setup')),
            actual_run=dict(actor_started=bool(rpc) or any(r.get('event') == 'root_snapshot' for r in events),
                requests=sum(r.get('event') == 'request_started' for r in rpc),
                event_count=len(events), agent_execution=result.get('agent_execution')),
            terminal=dict(finalized=finalized, result_present=bool(result),
                official=evidence, raw_reward=raw_reward, valid_official_reward=valid_reward,
                exception=exception, declared_judge_fallback=outcome.get('online_judge_unavailable_primary_protected'),
                outcome_classification=outcome.get('outcome_classification')),
            cleanup=dict(session_deleted_log_evidence='[agentbay] session deleted' in log,
                         driver_cleanup_complete=outcome.get('cleanup_complete')),
            RPC_usage=usage_from_ledger(rpc, finalized), driver_RPC_usage=outcome.get('actual_rpc_usage'),
            judge_records=judge, judge_auxiliary_usage=outcome.get('online_judge_auxiliary_usage'),
            late_actor_record={k: v for k, v in late_record.items() if k != 'online_pair_judge_records'},
            original_stopping_events=[{k: r[k] for k in ('event', 'timestamp', 'reason', 'total_turns', 'total_tokens', 'terminal') if k in r}
                for r in events if r.get('event') in ('sampling_interrupted', 'exact_token_stage_selected')],
            plain_chat_judge_response_usage=[r for r in rpc if r.get('usage_source') == 'openai.usage'],
            late_events=late, fourth_selection_same_pool_reference=selections,
            old_fullguide=dict(trial_directory=str(base_dir), official=base_evidence,
                raw_reward=base_reward, valid_official_reward=base_valid_reward,
                RPC_usage=base_outcome.get('actual_rpc_usage'),
                cleanup_session_deleted='[agentbay] session deleted' in (base_dir/'trial.log').read_text(errors='replace')),
            actual_reward_difference=(valid_reward-base_valid_reward
                if valid_reward is not None and base_valid_reward is not None else None)))
    counts = dict(fixed_cases=len(cases), live_matching_children=sum(c['proc']['live_matching_child'] for c in cases),
        trial_configs_present=sum(c['actual_setup']['trial_config_present'] for c in cases),
        VM_sessions_observed=sum(c['actual_setup']['VM_session_observed'] for c in cases),
        docker_ready=sum(c['actual_setup']['docker_ready'] for c in cases),
        actor_runs_observed=sum(c['actual_run']['actor_started'] for c in cases),
        actual_finalized=sum(c['terminal']['finalized'] for c in cases),
        official_valid_terminal=sum(c['terminal']['valid_official_reward'] is not None for c in cases),
        official_successes=sum(c['terminal']['valid_official_reward'] == 1 for c in cases),
        cleanup_deleted=sum(c['cleanup']['session_deleted_log_evidence'] for c in cases),
        judge_fallbacks=sum(c['terminal']['declared_judge_fallback'] is not None for c in cases),
        judge_calls_recorded=sum(len(c['judge_records']) for c in cases),
        plain_chat_judge_responses_observed=sum(len(c['plain_chat_judge_response_usage']) for c in cases),
        fourth_selections=sum(len(c['fourth_selection_same_pool_reference']) for c in cases),
        actual_accepts=sum(r['actual_accepted'] for c in cases for r in c['fourth_selection_same_pool_reference']),
        same_pool_choice_differences=sum(r['choice_differs'] for c in cases for r in c['fourth_selection_same_pool_reference']))
    totals = {}
    for name in ('input', 'output', 'cache'):
        parts = [c['RPC_usage'][name] for c in cases]
        totals[name] = dict(known_subtotal=sum(p['known_subtotal'] for p in parts),
            unknown_response_count=sum(p['unknown_response_count'] for p in parts),
            complete=all(p['complete'] for p in parts),
            total=sum(p['known_subtotal'] for p in parts) if all(p['complete'] for p in parts) else None)
    all_terminal = counts['actual_finalized'] == len(cases)
    all_valid = counts['official_valid_terminal'] == len(cases)
    base_valid = all(c['old_fullguide']['valid_official_reward'] is not None for c in cases)
    base_totals = {}
    for name in ('input', 'output', 'cache'):
        values = [(c['old_fullguide']['RPC_usage'] or {}).get(name+'_tokens') for c in cases]
        base_totals[name] = dict(known_subtotal=sum(x for x in values if integer(x)),
            complete=all(integer(x) for x in values),
            total=sum(values) if all(integer(x) for x in values) else None)
    judge_responses = [r for c in cases for r in c['plain_chat_judge_response_usage']]
    judge_totals = {}
    for name, key in [('input', 'prompt_tokens'), ('output', 'completion_tokens'), ('cache', 'cached_tokens')]:
        values = [((r['raw_usage'].get('prompt_tokens_details') or {}).get(key)
                   if name == 'cache' else r['raw_usage'].get(key)) for r in judge_responses]
        complete = (all_terminal and len(values) == counts['judge_calls_recorded']
                    and all(integer(x) for x in values))
        judge_totals[name] = dict(known_subtotal=sum(x for x in values if integer(x)),
            unknown_response_count=sum(not integer(x) for x in values),
            complete=complete, total=sum(values) if complete else None)
    report = dict(observed_at=datetime.now(timezone.utc).isoformat(),
        source_manifest=str(SOURCE/'driver-manifest.json'), queue=str(QUEUE/'owned_queue.json'),
        old_base_manifest=str(base_manifest_path), supervisor_pid=queue['pid'],
        supervisor_reporting_defect=dict(
            source='scripts/queue_online_pair_judge_fixed8_round32.py:49',
            supervisor_expected_filename='online-pair-judge-outcome.json',
            actual_driver_filename='single-tail-outcome.json',
            driver_source='scripts/run_online_pair_judge_late_preaction_trial_round32.py:131',
            consequence='Supervisor summary may contain unknown outcomes despite completed trials. Actual outcome files, verifier stdout/reward, result.json and cleanup logs are authoritative.',
            original_owned_queue_preserved=True),
        supervisor_proc_present=(Path('/proc')/str(queue['pid'])).exists(), counts=counts,
        all8_actual_terminal=all_terminal, all8_official_valid=all_valid,
        old_fullguide8_valid=base_valid,
        old_fullguide8_successes=sum(c['old_fullguide']['valid_official_reward'] == 1 for c in cases),
        final_all8_comparison=(dict(method_successes=counts['official_successes'],
            base_successes=sum(c['old_fullguide']['valid_official_reward'] == 1 for c in cases),
            paired_reward_difference_sum=sum(c['actual_reward_difference'] for c in cases),
            scope='Previously seen exploratory fixed8; a single run does not establish stable gain.')
            if all_terminal and all_valid and base_valid else None),
        aggregate_RPC_usage=totals, model_VM_USD=None,
        old_fullguide8_aggregate_RPC_usage=base_totals,
        plain_chat_judge_aggregate_usage=judge_totals,
        method_scope='Pair-dependent current-actor preference with MH-style acceptance; not a global single-action Gibbs target or invariance certificate.',
        denominator_scope='All eight fixed cases retained, including ineligible fourth actions, timeouts, fallback primary, and task failures. No eligible/winner filtering.',
        fallback_scope='Declared judge-unavailable fallback preserves primary. Official validity follows actual verifier artifacts, not judge availability.',
        cache_scope='Missing ordinary-chat cache usage remains unknown even when input/output usage is known.',
        chooser_design_review=dict(
            actual_uniforms=[dict(task=c['task'], log_uniform=r['log_uniform'],
                log_acceptance_ratio=r['log_acceptance_ratio'], accepted=r['actual_accepted'])
                for c in cases for r in c['fourth_selection_same_pool_reference']],
            sampling_seeds=[c['chooser_configuration']['sampling_seed'] for c in cases],
            shared_actor_seed_limitation='All configurations share sampling_seed 2026102691 and omit selection_seed. Frozen cumulative_mcmc_power.py initializes _rng from _sampling_seed; shared_prefix_late_preaction_mh.py uses its random draw for acceptance. Presentation seeds vary but do not independently seed acceptance.',
            realized_choice_effect='For each observed valid pair with log_uniform < -1, both possible strict binary preferences (ratio -1 or +1) accept the proposal. Zero preference also accepts: deterministic no preference effect on that realized same-pool choice.',
            generic_theoretical_effect='With a genuinely sampled independent uniform, proposal preference accepts with probability 1 and primary preference with probability exp(-1). The current shared realized uniforms must not be presented as generic proof of no preference effect.',
            future_review='After this fixed run, independently review a separate group-specific MH RNG with predeclared seeds. Do not choose seeds from current winners/rewards, edit active actors, or restart this run.'),
        observer_calls=dict(API=0, VM=0, GPU=0, download=0, fit=0, rerun=0, new_base=0), cases=cases)
    path = QUEUE / 'readonly_observer_report.json'
    observation_ledger = QUEUE / 'readonly_proc_observation_history.jsonl'
    report['proc_observation_history'] = str(observation_ledger)
    with observation_ledger.open('a') as stream:
        stream.write(json.dumps(dict(observed_at=report['observed_at'], counts=counts,
            children=[dict(task=c['task'], **c['proc']) for c in cases]))+'\n')
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    if all_terminal:
        reconciliation = dict(observed_at=report['observed_at'],
            supervisor_reporting_defect=report['supervisor_reporting_defect'],
            original_owned_queue=str(QUEUE/'owned_queue.json'),
            counts=counts, final_all8_comparison=report['final_all8_comparison'],
            aggregate_RPC_usage=totals, model_VM_USD=None,
            old_fullguide8_aggregate_RPC_usage=base_totals,
            plain_chat_judge_aggregate_usage=judge_totals,
            cases=[dict(task=c['task'], actual_outcome_path=c['actual_outcome_path'],
                terminal=c['terminal'], cleanup=c['cleanup'], RPC_usage=c['RPC_usage'],
                fourth_selection_same_pool_reference=c['fourth_selection_same_pool_reference'])
                for c in cases])
        (QUEUE/'queue_terminal_actual_outcome_reconciliation.json').write_text(
            json.dumps(reconciliation, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(dict(report=str(path), counts=counts, final=report['final_all8_comparison'])))


if __name__ == '__main__':
    observe()
