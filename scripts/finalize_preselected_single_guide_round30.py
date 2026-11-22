"""Retained-cost readback for the completed exploratory single-guide arm."""
import json
from datetime import datetime, timezone
from pathlib import Path

from scripts.analyze_v68_results import result_metadata
from scripts.observe_fair_single_tail_round26 import read
from scripts.shared_endpoint_actor_reservations import process_live

ROOT = Path('/cpfs01/pnx/power_agent')


def seconds(record):
    if not record or not record.get('started_at') or not record.get('finished_at'):
        return None
    parse = lambda value: datetime.fromisoformat(value.replace('Z', '+00:00'))
    return (parse(record['finished_at']) - parse(record['started_at'])).total_seconds()


def compact(row):
    directory = Path(row['trial'])
    outcome = read(directory/'single-tail-outcome.json')
    events = [json.loads(line) for line in (directory/'single-tail-rpc-usage.jsonl').read_text().splitlines()]
    responses = [e for e in events if e['event'] == 'response_received']
    usage = outcome['actual_rpc_usage']
    result = result_metadata(directory/'result.json')
    billing = outcome['frozen_encoder_billing']
    return dict(task=row['task'], name=row['name'], trial=str(directory),
        original_reused=not row.get('new_actor_trial', True), pid=row.get('pid'),
        driver_live=process_live(row.get('pid')), raw_reward=outcome['raw_reward'],
        effective_reward=outcome['effective_official_reward'],
        official_execution=outcome['official_execution'], cleanup_complete=outcome['cleanup_complete'],
        finished_at=outcome['finished_at'], usage=usage,
        noncache_input_tokens=usage['input_tokens']-usage['cache_tokens']
            if usage.get('complete_reported_usage') else None,
        model_response_seconds=sum(r['elapsed_seconds'] for r in responses),
        actor_execution_wall_seconds=seconds(result['agent_execution']),
        trial_setup_actor_verifier_cleanup_wall_seconds=outcome['elapsed_seconds'],
        encoder_requests=len(billing['observed_requests']),
        encoder_seconds=billing['known_encoder_seconds'],
        encoder_raw_tokens=sum(sum(r.get('encoder_raw_token_lengths', [])) for r in billing['observed_requests']),
        encoder_client_seconds=(outcome.get('paid_actor_record', {}).get('frozen_scorer') or {}).get('client_elapsed_seconds', 0),
        original_exception=outcome.get('original_exception'))


def aggregate(rows):
    valid = [r for r in rows if r['effective_reward'] is not None]
    complete = all(r['usage']['complete_reported_usage'] for r in rows)
    summary = dict(tasks=len(rows), valid=len(valid), unknown=len(rows)-len(valid),
        full_passes=sum(r['effective_reward'] == 1 for r in valid),
        reward_sum=sum(r['effective_reward'] for r in valid),
        usage_complete=complete, all_native_cleanup=all(r['cleanup_complete'] for r in rows),
        any_driver_live=any(r['driver_live'] for r in rows),
        missing_usage_responses=sum(r['usage']['missing_usage_responses'] for r in rows))
    for key in ('input_tokens', 'output_tokens', 'cache_tokens'):
        summary[key] = sum(r['usage'][key] for r in rows) if complete else None
    for key in ('noncache_input_tokens', 'actor_execution_wall_seconds'):
        summary[key] = sum(r[key] for r in rows) if all(r[key] is not None for r in rows) else None
    for key in ('model_response_seconds', 'trial_setup_actor_verifier_cleanup_wall_seconds',
                'encoder_requests', 'encoder_seconds', 'encoder_raw_tokens', 'encoder_client_seconds'):
        summary[key] = sum(r[key] for r in rows)
    return summary


def main():
    q = read(ROOT/'artifacts/single_guide_preselected_q36_once_queue_round29_20261012.json')
    new = [compact(r) for r in q['rows']]
    reused = [compact(dict(r, pid=None, new_actor_trial=False)) for r in q['reused_original_guides']]
    old = read(ROOT/'artifacts/single_tail_q36_fixed24_queue_round26_20261012.json')
    arms = {'B_uncapped': new+reused}
    for arm in ('full_guide', 'argmax', 'mh_other_kappa1'):
        arms[arm] = [compact(r) for r in old['rows'] if r['arm'] == arm]
    summaries = {arm: aggregate(rows) for arm, rows in arms.items()}
    b = summaries['B_uncapped']
    ratio_fields = ('output_tokens', 'noncache_input_tokens', 'input_tokens',
                    'actor_execution_wall_seconds', 'model_response_seconds',
                    'trial_setup_actor_verifier_cleanup_wall_seconds')
    comparisons = {arm: dict(reward_difference=(b['reward_sum']-summaries[arm]['reward_sum'])/8,
        ratios_B_over_reference={key:b[key]/summaries[arm][key] if summaries[arm][key] else None
                                 for key in ratio_fields})
        for arm in ('full_guide', 'argmax', 'mh_other_kappa1')}
    report = dict(at=datetime.now(timezone.utc).isoformat(), actor_API_VM_calls_from_readback=0,
        source_config_or_actor_changes=0, parent=dict(pid=q['pid'], actual_live=process_live(q['pid']),
            phase=q['phase'], updated_at=q.get('updated_at'), ended_at=q.get('ended_at')),
        all5_new_drivers_dead=all(not r['driver_live'] for r in new),
        all5_new_cleanup_complete=all(r['cleanup_complete'] for r in new),
        fixed8_effective_arm_complete=len(arms['B_uncapped']) == 8 and b['valid'] == 8,
        arms=summaries, comparisons=comparisons, rows=arms,
        incremental_new5_actual_cost=aggregate(new), reused3_cost=aggregate(reused),
        expense_boundary='Effective B arm includes three reused original attempts and five new attempts. '
                         'Only five new attempts are incremental global expense; original three must not be billed twice.',
        wall_scope='Sum of task wall durations, not elapsed parallel cohort completion time. '
                   'Actor wall includes controller and publication; trial wall includes setup/verifier/cleanup. '
                   'RPC response time sums paid requests and can overlap across two-head arms.',
        encoder_scope='Actual retained scorer service requests; encoder raw tokens are not actor returned tokens. '
                      'Model and VM USD remain unknown, not zero.',
        inference_scope='Label-seen exploratory B_uncapped single-guide seed mixture. Not scorer-free two-head A; '
                        'not a same-pool critic counterfactual or independent heldout confirmation.',
        model_VM_USD_unknown=True)
    path = ROOT/'artifacts/preselected_single_guide_terminal_cost_receipt_round30_20261012.json'
    path.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(artifact=str(path), at=report['at'], parent=report['parent'],
        all5_dead=report['all5_new_drivers_dead'], arms=summaries,
        comparisons=comparisons, incremental_new5=report['incremental_new5_actual_cost']), indent=2))


if __name__ == '__main__':
    main()
