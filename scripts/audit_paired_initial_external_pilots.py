"""Read recorded client requests, paid budgets and official labels; no fitting."""
import json
from datetime import datetime, timezone
from pathlib import Path
from scripts.paired_external_collection_support import ROOT, head_pair_validity
from scripts.audit_paired_guide_collection import native_prefix


def audit(directory):
    collection = json.loads((directory / 'collection.json').read_text())
    canary = json.loads(Path(collection['resource_canary']).read_text())
    prefix = json.loads(Path(collection['public_prefix_path']).read_text())
    heads = [collection['head_records'][str(i)] for i in (0, 1)]
    contexts = [native_prefix(h['response']) for h in heads]
    events = [json.loads(line) for line in (directory / 'agent/cumulative_mcmc_events.jsonl').read_text().splitlines()]
    matching = [e for e in events if e.get('event') == 'sample'
                and e.get('response') == heads[0]['response']['content']
                and e.get('completion_token_ids') == heads[0]['response']['completion_token_ids']
                and e.get('context_budget') == heads[0]['response']['extra']['context_budget']]
    secondary = json.loads(Path(collection['secondary_public_history']).read_text())
    first = secondary[0]['response']
    secondary_matches = all(first.get(k) == heads[1]['response'].get(k)
                            for k in ('content', 'prompt_token_ids', 'completion_token_ids', 'model_name'))
    validity = head_pair_validity(collection, directory, canary)
    p, limit = collection['prefix_used_tokens'], collection['original_token_limit']
    costs = [h['cost'] for h in heads]
    b = limit - p - sum(costs) - collection['scorer_returned_tokens']
    primary, suffix = collection['primary_all_rpc_usage'], collection['secondary_suffix_usage']
    total = collection['primary_final_tokens'] + collection['secondary_used_tokens'] - p
    reward_text = [(base / 'verifier/reward.txt').read_text().strip() for base in (directory, directory / 'secondary')]
    checks = dict(initial_prefix_empty=prefix['turns'] == [] and p == 0,
                  actual_client_context_ids_equal=all(c is not None for c in contexts) and contexts[0] == contexts[1],
                  primary_head_matches_recorded_native_sample=bool(matching),
                  secondary_head_matches_executed_public_history=secondary_matches,
                  both_model_responses_match_declared_model=all(h['response']['model_name'] == collection['candidate_seed_roles'][0]['model'] for h in heads),
                  shared_budget_arithmetic=b == collection['common_remaining_tokens'],
                  both_tail_allowances_equal_b=all(s['limit'] - s['used'] == b for s in collection['branch_resource_states']),
                  aggregate_paid_returned_arithmetic=total == collection['aggregate_returned_tokens'],
                  original_absolute_deadline_preserved=collection['original_deadline'] == collection['common_absolute_deadline'],
                  explicit_no_scorer=collection['scorer_present'] is False and collection['scorer_returned_tokens'] == 0,
                  original_labels_match_reward_files=[float(x) for x in reward_text] == validity['labels'],
                  actual_official_pair_valid=validity['valid'],
                  secondary_cleanup_complete=collection['secondary_cleanup_complete'] is True,
                  actual_vm_cleanup_log='[agentbay] session deleted' in (directory / 'trial.log').read_text())
    return dict(directory=str(directory), public_instruction_group=collection['public_instruction_group'],
                status=collection['status'], fit_group_permission=collection['protocol_group_fit_permission'],
                pair_fit_allowed=collection['fit_allowed'], checks=checks, all_checks_passed=all(checks.values()),
                model=collection['candidate_seed_roles'][0]['model'], client_base_context_tokens=[len(c) if c is not None else None for c in contexts],
                H=collection['head_cap'], P=p, candidate_paid_costs=costs, O=collection['scorer_returned_tokens'], b=b,
                branch_resource_states=collection['branch_resource_states'], common_remaining_seconds=collection['common_remaining_seconds'],
                fork_setup_seconds=collection['fork_setup_seconds'], candidate_seed_roles=collection['candidate_seed_roles'],
                candidate_exchangeability_established=collection['candidate_exchangeability_established'],
                labels=validity['labels'], paired_outcome_T=validity['paired_outcome_T'], official_execution=validity['official_execution'],
                aggregate_paid_returned_tokens=total,
                aggregate_input_tokens=primary['n_input_tokens']+suffix['prompt_tokens'],
                aggregate_cache_tokens=primary['n_cache_tokens']+suffix['cache_tokens'],
                primary_rpc_usage=primary, secondary_rpc_usage=suffix,
                cost_usd=None, unpriced_costs=['model tariffs', 'VM preparation/fork/verification', 'encoder/scorer absent'],
                native_request_scope='Actual recorded client request token IDs, not provider internal state or full physical process-memory equivalence')


def main():
    rows = [audit(ROOT / 'artifacts/paired_external_collection_20261011' /
                  f'tmax-1a03-initial-head-{model}-training-pilot-20261011') for model in ('q36', 'q35')]
    report = dict(at=datetime.now(timezone.utc).isoformat(), rows=rows,
                  independent_public_instruction_groups=len({r['public_instruction_group'] for r in rows}),
                  separate_model_priors=2, useful_nonzero_pair_targets=sum(r['paired_outcome_T'] != 0 for r in rows),
                  aggregate_paid_returned_tokens=sum(r['aggregate_paid_returned_tokens'] for r in rows),
                  aggregate_input_tokens=sum(r['aggregate_input_tokens'] for r in rows),
                  aggregate_cache_tokens=sum(r['aggregate_cache_tokens'] for r in rows),
                  claim='Data-pipeline validation only; one task across two priors is not two independent task groups or positive ranking evidence.',
                  scorer_fitted=False, actor_weights_changed=False, new_actor_calls=0, new_VM_calls=0)
    target=ROOT / 'artifacts/paired_initial_external_pilots_readback_20261011.json'
    target.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(report=str(target), independent_task_groups=report['independent_public_instruction_groups'],
                         all_checks_passed=all(r['all_checks_passed'] for r in rows), returned_tokens=report['aggregate_paid_returned_tokens'])))


if __name__ == '__main__': main()
