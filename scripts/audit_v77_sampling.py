"""Read-only v77 audit; parse compact events and skip token-array records."""

from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
KINDS = {
    'training_experience_target_frozen', 'exact_token_proposal',
    'exact_token_stage_selected', 'cost_aware_token_cut_draw',
    'environment_promoted', 'sampling_interrupted', 'checkpoint_saved',
    'checkpoint_loaded', 'exact_token_proposal_budget_skip',
}


def quantiles(values):
    if not values:
        return None
    values = sorted(values)
    return dict(n=len(values), minimum=values[0], median=statistics.median(values),
                p90=values[math.floor(.9*(len(values)-1))], maximum=values[-1])


def audit_events(path, beta):
    counts = Counter()
    ratios, depths, residuals, delta_f, suffixes = [], [], [], [], []
    final, last, memory, interruptions = {}, {}, {}, []
    with path.open('rb') as stream:
        for line in stream:
            # Event is always the first key; samples carry huge text/arrays.
            head = line[:160].decode(errors='replace')
            try:
                kind = head.split('"', 4)[3]
            except IndexError:
                continue
            if kind not in KINDS:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                counts['truncated_event_lines'] += 1
                continue
            counts[kind] += 1
            if kind == 'training_experience_target_frozen':
                memory = e
            elif kind == 'exact_token_proposal':
                ratio = e['log_acceptance_ratio']
                ratios.append(ratio)
                counts['accepts'] += bool(e['accepted'])
                counts['log_ratio_above_20'] += ratio > 20
                counts['log_ratio_below_minus20'] += ratio < -20
                counts['suffix_tokens'] += e['proposed_tokens']-e['token_cut']
                counts['rejected_suffix_tokens'] += (e['proposed_tokens']-e['token_cut'])*(not e['accepted'])
                counts['proposal_wall_seconds'] += e.get('proposal_wall_seconds', 0)
                suffixes.append(e['proposed_tokens']-e['token_cut'])
                expected = (e['target_log_ratio']+e['proposal_log_ratio']+
                            math.log(e['reverse_cut_probability']/e['forward_cut_probability']))
                residuals.append(abs(expected-ratio))
                if beta < 1.5 and memory.get('guide_chars', 0):
                    dpd = -e['proposal_log_ratio']  # Native T=1 proposal p_D.
                    dp0 = (e['target_log_ratio']-beta*dpd)/(1.5-beta)
                    delta_f.append(dpd-dp0)
            elif kind == 'cost_aware_token_cut_draw':
                depths.append(e['rewound_tokens'])
                counts['execution_boundary_cuts'] += bool(e.get('is_execution_boundary'))
                counts['write_boundary_cuts'] += bool(e.get('is_write_boundary'))
                counts['public_failure_boundary_cuts'] += bool(e.get('is_public_failure_boundary'))
            elif kind == 'exact_token_stage_selected':
                last = e
                counts['stages_without_scored_proposal'] += e.get('scored_proposals', 0) == 0
                counts['scored_proposals_in_stages'] += e.get('scored_proposals', 0)
            elif kind == 'environment_promoted':
                final = e
            elif kind == 'sampling_interrupted':
                interruptions.append({k:e.get(k) for k in ('reason', 'message')})
            elif kind in ('checkpoint_saved', 'checkpoint_loaded'):
                counts[kind+'_seconds'] += e.get('wall_seconds', 0)
    n = counts['exact_token_proposal']
    return dict(counts=dict(counts), acceptance_rate=counts['accepts']/n if n else None,
                log_acceptance_ratio=quantiles(ratios), rewind_tokens=quantiles(depths),
                proposed_suffix_tokens=quantiles(suffixes),
                max_acceptance_formula_residual=max(residuals, default=0),
                delta_memory_density_ratio=quantiles(delta_f),
                guide_chars=memory.get('guide_chars'),
                last_stage={k:last.get(k) for k in ('stage', 'total_tokens', 'terminal',
                    'incumbent_generated_tokens', 'proposal_generated_tokens', 'proposal_token_credit')},
                stop_reason=final.get('stop_reason'), interruptions=interruptions)


def main():
    manifest = json.loads((ROOT/'artifacts/v77_full89_launch_20261005.json').read_text())
    results = json.loads((ROOT/'artifacts/v77_current_results_20261006.json').read_text())
    memories = json.loads(Path(manifest['frozen_training_memory']).read_text())['records']
    guides = {r['task']:r for r in memories}
    report = dict(at=datetime.now(timezone.utc).isoformat(), arms=[],
                  memory=dict(tasks=len(memories), nonempty=sum(bool(r['guide']) for r in memories),
                    grounded_lessons=sum(len(r.get('grounded_lessons', [])) for r in memories),
                    reference_quality=dict(Counter(ref['quality'] for r in memories for ref in r['references']))),
                  scope='Observational audit; no candidate outcome labels, causal memory attribution or MCMC ESS available')
    for arm in manifest['arms']:
        scored = next(a for a in results['arms'] if a['host']==arm['host'])
        rows_by_dir = {str(Path(r['result']).parent):r for r in scored['tasks']}
        rows = []
        for stage in arm['stages']:
            for path in sorted(Path(stage['job']).glob('*/agent/cumulative_mcmc_events.jsonl')):
                directory = str(path.parent.parent)
                row = rows_by_dir.get(directory, {})
                task = row.get('task', path.parent.parent.name.rsplit('__', 1)[0])
                audited = audit_events(path, arm['beta'])
                audited.update(task=task, reward=row.get('reward'), exception_type=(row.get('exception') or {}).get('exception_type'),
                               guide=guides[task]['guide'], event_file=str(path))
                rows.append(audited)
        totals = Counter()
        for row in rows:
            totals.update(row['counts'])
        n = totals['exact_token_proposal']
        summary = dict(totals=dict(totals), acceptance_rate=totals['accepts']/n if n else None,
            rejected_suffix_fraction=totals['rejected_suffix_tokens']/totals['suffix_tokens'] if totals['suffix_tokens'] else None,
            saturated_ratio_fraction=(totals['log_ratio_above_20']+totals['log_ratio_below_minus20'])/n if n else None,
            task_acceptance_rates=quantiles([r['acceptance_rate'] for r in rows if r['acceptance_rate'] is not None]),
            task_median_rewind=quantiles([r['rewind_tokens']['median'] for r in rows if r['rewind_tokens']]),
            max_acceptance_formula_residual=max(r['max_acceptance_formula_residual'] for r in rows),
            stop_reasons=dict(Counter(r['stop_reason'] for r in rows)),
            memory_groups={})
        for has_memory in (True, False):
            graded = [r for r in scored['tasks'] if r['reward'] is not None and bool(guides[r['task']]['guide'])==has_memory]
            summary['memory_groups'][str(has_memory)] = dict(graded=len(graded), passed=sum(r['reward']==1 for r in graded))
        report['arms'].append(dict(host=arm['host'], beta=arm['beta'], summary=summary, tasks=rows))
        print(json.dumps(dict(host=arm['host'], summary=summary), ensure_ascii=False), flush=True)
    destination = ROOT/'artifacts/v77_sampling_audit_20261006.json'
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print('Saved', destination)


if __name__ == '__main__':
    main()
