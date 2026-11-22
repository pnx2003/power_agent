"""Read actual prefix-pair trials and retain all sixteen outcomes and fees."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time

ROOT = Path('/cpfs01/pnx/power_agent')
MANIFEST = ROOT / 'artifacts/prefix128_actor_source_round37_20261012/driver-manifest.json'
OUTPUT = ROOT / 'artifacts/prefix128_actual_results_round37_20261012.json'


def observe():
    manifest = json.loads(MANIFEST.read_text())
    rows = []
    actual_records = {}
    for item in manifest['trials']:
        config = json.loads(Path(item['configuration']).read_text())
        directory = Path(config['trials_dir']) / config['trial_name']
        path = directory / 'single-tail-outcome.json'
        outcome = {}
        if path.exists():
            try:
                outcome = json.loads(path.read_text())
            except json.JSONDecodeError:
                # Drivers publish large JSON records directly; reread on the next observation.
                pass
        records = outcome.get('prefix128_execution', {}).get('records', [])
        actual_records[item['task'], item['arm']] = records
        usage = outcome.get('actual_rpc_usage') or {}
        paid = outcome.get('paid_actor_record', {}).get('late_preaction', {})
        rows.append(dict(name=item['name'], task=item['task'], arm=item['arm'], endpoint=item['endpoint'],
            directory=str(directory), outcome=str(path), phase=outcome.get('phase', 'not_started_or_not_published'),
            finalized=outcome.get('phase') == 'native_trial_finalized',
            reward=outcome.get('effective_official_reward'), raw_reward=outcome.get('raw_reward'),
            official_valid=outcome.get('official_execution', {}).get('valid'),
            exception_type=(outcome.get('original_exception') or {}).get('exception_type'),
            cleanup_complete=outcome.get('cleanup_complete'),
            judge_fallback=outcome.get('online_judge_unavailable_primary_protected'),
            returned_budget_used=paid.get('returned_output_tokens'),
            prefix_opportunities=len(records),
            selected=[r.get('selected') for r in records],
            valid_selection_events=sum('accepted' in r for r in records),
            criterion_changed_choice=sum(r.get('accepted') is False for r in records),
            prefix_summary=[{k:r.get(k) for k in ('selected', 'accepted', 'raw_potentials',
                'effective_potentials', 'log_uniform', 'log_ratio', 'judge_fallback', 'primary',
                'proposal', 'chosen_tail')} for r in records],
            requests=usage.get('requests', 0), responses=usage.get('responses', 0),
            known_input=usage.get('known_input_tokens', 0), known_output=usage.get('known_output_tokens', 0),
            known_cache=usage.get('known_cache_tokens', 0),
            input_complete=usage.get('component_complete_reported_usage', {}).get('input'),
            output_complete=usage.get('component_complete_reported_usage', {}).get('output'),
            cache_complete=usage.get('component_complete_reported_usage', {}).get('cache')))
    arms = {}
    for arm in ('pair_mh', 'same_paid_neutral'):
        selected = [r for r in rows if r['arm'] == arm]
        arms[arm] = dict(fixed_cases=len(selected), finalized=sum(r['finalized'] for r in selected),
            valid=sum(r['reward'] is not None for r in selected), passed=sum(r['reward'] == 1 for r in selected),
            unknown=sum(r['finalized'] and r['reward'] is None for r in selected),
            cleaned=sum(r['cleanup_complete'] is True for r in selected),
            opportunities=sum(r['prefix_opportunities'] for r in selected),
            criterion_changed_choices=sum(r['criterion_changed_choice'] for r in selected),
            fallbacks=sum(bool(r['judge_fallback']) for r in selected),
            budget_overruns=[r['name'] for r in selected if r['returned_budget_used'] is not None and r['returned_budget_used'] > 8192],
            RPC={k:sum(r[k] for r in selected) for k in ('requests', 'responses', 'known_input', 'known_output', 'known_cache')},
            component_totals_complete={k:all(r[k + '_complete'] is True for r in selected)
                for k in ('input', 'output', 'cache')})
    pairs = []
    for task in sorted({r['task'] for r in rows}):
        selected = {r['arm']:r for r in rows if r['task'] == task}
        a, b = selected['pair_mh'], selected['same_paid_neutral']
        old_item = next(r for r in manifest['trials'] if r['task'] == task)
        old_config = json.loads(Path(old_item['original_base_configuration']).read_text())
        old_path = Path(old_config['trials_dir']) / old_config['trial_name'] / 'single-tail-outcome.json'
        baseline = json.loads(old_path.read_text())
        old_reward = baseline.get('effective_official_reward')
        a_records = actual_records[task, 'pair_mh']
        b_records = actual_records[task, 'same_paid_neutral']
        prefix_pools_equal = None
        if a_records and b_records:
            prefix_pools_equal = all(a_records[0].get(k) == b_records[0].get(k)
                for k in ('primary_prefix_IDs', 'proposal_prefix_IDs'))
        pairs.append(dict(task=task, method=a['reward'], same_paid_neutral=b['reward'], old_base=old_reward,
            both_current_valid=a['reward'] is not None and b['reward'] is not None,
            observed_first_prefix_pair_IDs_equal=prefix_pools_equal,
            observed_pools_scope='Equality of saved token IDs only; not a whole-trajectory counterfactual guarantee.'))
    common = [p for p in pairs if p['both_current_valid']]
    report = dict(at=datetime.now(timezone.utc).isoformat(), source_manifest=str(MANIFEST),
        all16_finalized=all(r['finalized'] for r in rows), all16_cleaned=all(r['cleanup_complete'] is True for r in rows),
        phases=dict(Counter(r['phase'] for r in rows)), arms=arms,
        paired_valid=dict(tasks=len(common), method=sum(p['method'] == 1 for p in common),
            neutral=sum(p['same_paid_neutral'] == 1 for p in common),
            gains=sum(p['method'] == 1 and p['same_paid_neutral'] != 1 for p in common),
            losses=sum(p['method'] != 1 and p['same_paid_neutral'] == 1 for p in common)),
        cases=rows, pairs=pairs, model_VM_USD=None,
        infrastructure_canary_output_tokens=28, opus_consultation_separate=True, fable_calls=0,
        scope='All fixed16 retained; only completed original official results are outcomes. Eight seen tasks, independent arm samples, no counterfactual reward or stationary committor guarantee.')
    temporary = OUTPUT.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(OUTPUT)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    while True:
        report = observe()
        if not args.watch or report['all16_finalized']:
            print(json.dumps({k:v for k,v in report.items() if k not in ('cases', 'pairs')}))
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
