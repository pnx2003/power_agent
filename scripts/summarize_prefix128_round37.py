"""Final paired results and actual fee bounds; run only after all fixed trials."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np
from scripts.observe_prefix128_round37 import observe

ROOT = Path('/cpfs01/pnx/power_agent')


def cache_bounds(directory):
    lower = 0
    upper = 0
    input_total = 0
    output_total = 0
    starts = 0
    responses = 0
    complete = True
    for line in (Path(directory) / 'single-tail-rpc-usage.jsonl').open():
        row = json.loads(line)
        if row.get('event') == 'request_started':
            starts += 1
        if row.get('event') != 'response_received':
            continue
        responses += 1
        usage = row.get('raw_usage') or {}
        prompt = usage.get('prompt_tokens')
        output = usage.get('completion_tokens')
        cached = usage.get('cached_tokens') if row.get('usage_source') == 'sglang.meta_info' else (
            usage.get('prompt_tokens_details') or {}).get('cached_tokens')
        if not isinstance(prompt, int) or not isinstance(output, int):
            complete = False
            continue
        input_total += prompt
        output_total += output
        if isinstance(cached, int):
            lower += cached
            upper += cached
        else:
            upper += prompt
    complete = complete and starts == responses
    return dict(requests=starts, responses=responses, input_tokens=input_total if complete else None,
        output_tokens=output_total if complete else None, known_input_subtotal=input_total,
        known_output_subtotal=output_total, cache_interval=[lower, upper] if complete else None,
        noncache_input_interval=[input_total - upper, input_total - lower] if complete else None,
        scope='Conditional bounds: an unreported cache count is between zero and that response prompt count. Unknown/lost requests prevent a finite total bound.')


def main():
    result = observe()
    assert result['all16_finalized'], 'Finish the fixed cohort before analysis'
    valid = [p for p in result['pairs'] if p['both_current_valid']]
    differences = np.array([float(p['method'] == 1) - float(p['same_paid_neutral'] == 1) for p in valid])
    gains = result['paired_valid']['gains']
    losses = result['paired_valid']['losses']
    discordant = gains + losses
    pvalue = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(gains, losses) + 1)) / (2 ** discordant)) if discordant else 1.
    rng = np.random.default_rng(2026103701)
    interval = (100 * np.quantile(rng.choice(differences, size=(20000, len(differences))).mean(axis=1), [.025, .975])).tolist() if len(differences) else None
    fees = {}
    raw_outputs_match = []
    for arm in ('pair_mh', 'same_paid_neutral'):
        selected = [r for r in result['cases'] if r['arm'] == arm]
        bounded = [cache_bounds(r['directory']) for r in selected]
        complete = all(r['input_tokens'] is not None for r in bounded)
        lower = sum(r['cache_interval'][0] for r in bounded) if complete else None
        upper = sum(r['cache_interval'][1] for r in bounded) if complete else None
        input_total = sum(r['input_tokens'] for r in bounded) if complete else None
        output_total = sum(r['output_tokens'] for r in bounded) if complete else None
        fees[arm] = dict(input_tokens=input_total, output_tokens=output_total,
            cache_interval=[lower, upper] if complete else None,
            noncache_input_interval=[input_total - upper, input_total - lower] if complete else None,
            requests=sum(r['requests'] for r in bounded), responses=sum(r['responses'] for r in bounded),
            model_VM_USD=None)
        for row, actual in zip(selected, bounded):
            raw_outputs_match.append(dict(name=row['name'], actual_output=actual['output_tokens'],
                returned_budget_used=row['returned_budget_used'],
                equal=actual['output_tokens'] == row['returned_budget_used']))
    manifest = json.loads(Path(result['source_manifest']).read_text())
    baselines = {}
    for item in manifest['trials']:
        if item['task'] in baselines:
            continue
        c = json.loads(Path(item['original_base_configuration']).read_text())
        p = Path(c['trials_dir']) / c['trial_name'] / 'single-tail-outcome.json'
        d = json.loads(p.read_text())
        baselines[item['task']] = dict(reward=d.get('effective_official_reward'),
            known_output=(d.get('actual_rpc_usage') or {}).get('known_output_tokens'), path=str(p))
    base_output = sum(r['known_output'] for r in baselines.values()) if all(isinstance(r['known_output'], int) for r in baselines.values()) else None
    output_ratio = fees['pair_mh']['output_tokens'] / fees['same_paid_neutral']['output_tokens'] if fees['pair_mh']['output_tokens'] is not None and fees['same_paid_neutral']['output_tokens'] else None
    three_way = [p for p in valid if p['old_base'] is not None]
    report = dict(at=datetime.now(timezone.utc).isoformat(), phase='fixed16_analysis_complete',
        source_results=str(ROOT / 'artifacts/prefix128_actual_results_round37_20261012.json'),
        arms=result['arms'], paired_valid=result['paired_valid'],
        gain_pp=float(100 * differences.mean()) if len(differences) else None,
        task_bootstrap_95_pp=interval, bootstrap_seed=2026103701, bootstrap_draws=20000,
        exact_two_sided_discordance_pvalue=pvalue,
        actual_RPC_fee_bounds=fees, output_ratio_MH_over_neutral=output_ratio,
        actual_output_equals_returned_budget=raw_outputs_match,
        all16_cleanup_complete=result['all16_cleaned'],
        common_valid_three_way=dict(tasks=len(three_way),
            method=sum(p['method'] == 1 for p in three_way),
            neutral=sum(p['same_paid_neutral'] == 1 for p in three_way),
            historical_base=sum(p['old_base'] == 1 for p in three_way)),
        historical_base=dict(valid=sum(r['reward'] is not None for r in baselines.values()),
            passed=sum(r['reward'] == 1 for r in baselines.values()), output_tokens=base_output,
            MH_output_ratio=fees['pair_mh']['output_tokens'] / base_output if fees['pair_mh']['output_tokens'] is not None and base_output else None,
            scope='Previously completed same-config baseline reused; endpoints and sampling realizations differ. Contemporary primary control is same_paid_neutral.'),
        all_fixed_task_pairs=result['pairs'], infrastructure_canary_output_tokens=28,
        math_counterexample=str(ROOT / 'artifacts/pair_criterion_weighted_gain_math_round37_20261012.json'),
        opus_review=str(ROOT / 'artifacts/claude_opus_prefix128_round37_review_20261012.json'), fable_calls=0,
        interpretation_limits=['Eight already-seen tasks, one generation seed; exploratory, not an untouched test set.',
            'A task gain does not alone identify judge causality: independently observed histories and candidate pools may differ.',
            'The criterion contrast, actual use of the criterion, returned-token cost and global stability are separate conclusions.',
            'Cache intervals are bounds, and no provider or VM USD multiplier is established.'])
    path = ROOT / 'artifacts/prefix128_final_analysis_round37_20261012.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('actual_output_equals_returned_budget', 'all_fixed_task_pairs')}))


if __name__ == '__main__':
    main()
