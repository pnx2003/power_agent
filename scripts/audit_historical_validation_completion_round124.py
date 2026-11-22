"""Read saved responses and consolidate the registered validation's completion."""
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT = Path('/cpfs01/pnx/power_agent')
ART = ROOT / 'artifacts'


def read(path):
    return json.loads(path.read_text())


def main():
    evidence = read(ART / 'historical_validation_evidence_round112_20261015.json')
    suite = evidence['validation_suite']
    experiments = {}
    for name, experiment in suite['reasoned_comparators'].items():
        directory = Path(experiment['source'])
        pairs = read(directory / 'analysis_pairs.json')['pairs']
        protocol = read(directory / 'protocol.json')
        responses = {
            variant: {file.stem: read(file) for file in (directory / 'scores' / variant).glob('*.json')}
            for variant in ['pair_reasoned', 'pair_reasoned_reversed']
        }
        pending = []
        errors = []
        order_checks = 0
        token_checks = 0
        for pair in pairs:
            records = [responses[variant].get(pair['pair_id']) for variant in responses]
            for variant, record in zip(responses, records):
                if record is None or record['phase'] != 'complete':
                    pending.append(dict(pair=pair['pair_id'], variant=variant,
                                        phase=record['phase'] if record else 'not_started'))
                    continue
                if set(record['candidate_order']) != {pair['base'], pair['method']}:
                    errors.append(dict(pair=pair['pair_id'], issue='candidate identities'))
                if not (record['requested_max_new_tokens'] == protocol['native_reasoning_max_new_tokens']
                        and 0 <= record['completion_tokens'] <= record['requested_max_new_tokens']):
                    errors.append(dict(pair=pair['pair_id'], issue='recorded output budget'))
                token_checks += 1
            if all(records) and all(record['phase'] == 'complete' for record in records):
                if records[0]['candidate_order'] != list(reversed(records[1]['candidate_order'])):
                    errors.append(dict(pair=pair['pair_id'], issue='order reversal'))
                order_checks += 1
        experiments[name] = dict(planned_pairs=len(pairs), planned_requests=2 * len(pairs),
            completed_response_budget_checks=token_checks, completed_reversal_checks=order_checks,
            pending=pending, errors=errors, costs=experiment['costs'],
            inference_scope=dict(model=protocol['model'],
                labels_used=protocol['labels_used_for_inference'],
                hidden_verifier_outputs_used=protocol['hidden_verifier_output_in_public_inputs'],
                new_random_seed_repeats=protocol['generations_are_new_random_seed_repeats']))
    snapshot = read(ART / 'historical_candidate_snapshot_audit_round123_20261015.json')
    candidate_checks = {key: snapshot[key] for key in [
        'all_source_outcomes_still_official_valid', 'all_rewards_match_original_source',
        'public_candidate_coverage_verified', 'within_pair_task_and_cohort_match',
        'recomputed_context_ids_match_truncated_ids']}
    requests_complete = all(not e['pending'] and not e['errors'] for e in experiments.values())
    result = dict(at=datetime.now(timezone.utc).isoformat(),
        scope='Registered historical validation, not a fresh online efficacy confirmation.',
        requirements=dict(
            frozen_candidate_source_consistency=candidate_checks,
            full_registered_comparisons=experiments,
            process_diagnostics=dict(attempts=len(suite['execution_diagnostics']['attempts']),
                all_cleaned=suite['execution_diagnostics']['all_attempts_cleaned'],
                source=suite['execution_diagnostics']['source']),
            literature=suite['literature'],
            learned_value_and_conditional_ranking_sources=[
                str(ART / 'completed_value_audit_round121_20261015.json'),
                str(ART / 'conditional_terminal_ranking_round122_20261015/analysis.json')]),
        controllers=suite['status']['active_comparison_controllers'],
        incremental_costs=suite['incremental_costs'],
        complete=requests_complete and all(candidate_checks.values())
            and suite['status']['ready_for_completion_audit'],
        limitations=suite['limitations'])
    path = ART / 'historical_validation_completion_audit_round124_20261015.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(complete=result['complete'],
        experiments={name: dict(completed=e['completed_response_budget_checks'],
            planned=e['planned_requests'], pending=len(e['pending']), errors=e['errors'])
            for name, e in experiments.items()}, controllers=result['controllers']),
        ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
