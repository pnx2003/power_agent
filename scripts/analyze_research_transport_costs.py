"""Observed component rejection and returned-cost evidence, never actor input."""
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from scripts.analyze_v68_results import result_metadata
from scripts.audit_research_selection import verifier_audit

ROOT = Path('/cpfs01/pnx/power_agent')


def distribution(values):
    if not values:
        return dict(n=0)
    return dict(n=len(values), mean=float(np.mean(values)),
                minimum_median_maximum=np.quantile(values, [0, .5, 1]).tolist())


def inspect(cell, result):
    paths = sorted(Path(cell['job']).glob('*/agent/cumulative_mcmc_events.jsonl'))
    if not paths:
        return None
    branches = defaultdict(list)
    densities = []
    protected = Counter()
    counts = Counter()
    limits = 0
    component = 'unspecified'
    critic_input = critic_output = 0
    density_wall = 0.
    ledger = {}
    returned = None
    for line in paths[-1].open():
        row = json.loads(line)
        event = row['event']
        counts[event] += 1
        if event == 'action_boundary_domain_frozen':
            limits = row['maximum_eligible_response_tokens']
        elif event in ['delayed_acceptance_stage1', 'pair_preference_comparison']:
            component = row['component']
        elif event == 'original_reference_density_comparison':
            component = row.get('sampled_component', 'unspecified')
            if component == 'memory':
                densities.append(dict(correction=row['p0_proposed']-row['p0_current']
                    +row['qm_current']-row['qm_proposed'],
                    reasoning_tokens=row.get('frozen_original_reasoning_tokens', 0),
                    proxy_potential_gap=row['public_log_potentials'][1]-row['public_log_potentials'][0]))
        elif event == 'action_boundary_proposal':
            branches[component].append(row)
        elif event == 'action_boundary_protected':
            if row['reason'] == 'wall_budget_consumed_by_primary':
                protected['primary_consumed_wall_budget'] += 1
            elif limits == 0:
                protected['zero_frozen_support'] += 1
            elif row.get('response_tokens', 0) > limits:
                protected['longer_than_frozen_support'] += 1
            else:
                protected['other_ineligible_response'] += 1
        elif event == 'public_value_scored':
            critic_input += row['prompt_tokens']
            critic_output += row['completion_tokens']
        elif event == 'original_reference_density_summary':
            density_wall = row['separately_scored_wall_sec']
        elif event == 'action_boundary_summary':
            ledger = row['generation_ledger']
            returned = row['returned_output_tokens']
    branch_summary = {}
    for name, rows in branches.items():
        branch_summary[name] = dict(comparisons=len(rows), accepted=sum(r['accepted'] for r in rows),
            valid_proposal_tokens=sum(r['proposed_tokens'] for r in rows),
            rejected_valid_proposal_tokens=sum(r['proposed_tokens'] for r in rows if not r['accepted']),
            proxy_gap=distribution([r['proposed_value']-r['current_value'] for r in rows]))
    return dict(host=cell['host'], model=cell['model_name'], task=cell['task'], arm=cell['arm'],
        seed=cell['seed'], job=cell['job'], raw_reward=result['reward'],
        verifier_status=verifier_audit(result)['status'],
        usage={k:result[k] for k in ['n_input_tokens', 'n_cache_tokens', 'n_output_tokens']},
        branches=branch_summary, protected_boundaries=dict(protected), events=dict(counts),
        memory_log_density_correction=distribution([r['correction'] for r in densities]),
        memory_correction_below_minus4=sum(r['correction'] < -4 for r in densities),
        reasoning_anchor_tokens=distribution([r['reasoning_tokens'] for r in densities]),
        cross_density_wall_sec=density_wall,
        critic_input_tokens=critic_input, critic_output_tokens=critic_output,
        terminal_returned_ledger=returned, generation_ledger=ledger,
        critic_semantics='relative_pair_preference' if counts['pair_preference_comparison'] else 'unary_success_proxy')


def main():
    m = json.loads((ROOT/'artifacts/research_expanded_boundary_launch_20261011.json').read_text())
    records = []
    for cell in m['cells']:
        if cell['arm'] in ['guide', 'base']:
            continue
        paths = sorted(Path(cell['job']).glob('*/result.json'))
        if not paths:
            continue
        result = max((result_metadata(path) for path in paths), key=lambda r:r['finished_at'] or '')
        if result['exception'] is not None or result['reward'] is None:
            continue
        row = inspect(cell, result)
        if row:
            records.append(row)
    aggregate = []
    groups = defaultdict(list)
    for row in records:
        if row['verifier_status'] == 'no_detected_infrastructure_error':
            groups[row['model'], row['arm']].append(row)
    for (model, arm), rows in sorted(groups.items()):
        branches = defaultdict(Counter)
        protected = Counter()
        for row in rows:
            protected.update(row['protected_boundaries'])
            for name, branch in row['branches'].items():
                branches[name].update({k:branch[k] for k in ['comparisons', 'accepted',
                    'valid_proposal_tokens', 'rejected_valid_proposal_tokens']})
        aggregate.append(dict(model=model, arm=arm, completed=len(rows),
            passed=sum(r['raw_reward'] == 1 for r in rows),
            branches={name:dict(stats) for name, stats in branches.items()},
            protected_boundaries=dict(protected),
            total_usage={key:sum(r['usage'][key] for r in rows) for key in ['n_input_tokens', 'n_cache_tokens', 'n_output_tokens']},
            critic_input_tokens=sum(r['critic_input_tokens'] for r in rows),
            critic_output_tokens=sum(r['critic_output_tokens'] for r in rows),
            cross_density_wall_sec=sum(r['cross_density_wall_sec'] for r in rows),
            memory_correction_below_minus4=sum(r['memory_correction_below_minus4'] for r in rows)))
        aggregate[-1]['request_failure_events_with_unknown_unreturned_usage']=sum(
            r['events'].get('action_boundary_proposal_failed',0)+r['events'].get('action_boundary_score_failed',0)
            for r in rows)
    out = dict(at=datetime.now(timezone.utc).isoformat(), records=records, aggregate=aggregate,
        labels_exported_online=False, actor_parameters_fit=False,
        interpretation='Descriptive completed-attempt mechanism evidence. Branch acceptances are selected along different trajectories, '
            'not random paired counterfactual effects. Valid proposal token totals omit failed/invalid proposals; total result usage includes all returned costs. '
            'Memory correction below -4 concerns bounded lambda<=4 unary potentials; arbitrary pairwise log odds are not bounded by 4. '
            'Archived attempts and ongoing usage are accounted separately in the progress report.')
    path = ROOT/'artifacts/research_transport_costs_20261011.json'
    path.write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(dict(report=str(path), completed=len(records), groups=len(aggregate))))


if __name__ == '__main__':
    main()
