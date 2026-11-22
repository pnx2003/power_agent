"""Exact finite checks of the read-only partner's proposed next intervention."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json

ROOT = Path('/cpfs01/pnx/power_agent')


def stopped_samples(p, cap=5):
    mean, contrast, mass = F(0), F(0), F(0)
    for draws in product((0, 1), repeat=cap):
        probability = p ** sum(draws) * (1-p) ** (cap-sum(draws))
        stop = cap
        for t in range(2, cap+1):
            if len(set(draws[:t])) == 2:
                stop = t
                break
        mean += probability * F(sum(draws[:stop]), stop)
        contrast += probability * int(len(set(draws[:stop])) == 2)
        mass += probability
    assert mass == 1
    assert contrast == 1-p**cap-(1-p)**cap
    return dict(true_fixed_policy_Q=str(p), expected_stopped_empirical_success=str(mean),
                bias=str(mean-p), probability_task_contrast_observed=str(contrast),
                expected_contrast_tasks_among20=str(20*contrast))


def main():
    # All candidate states have the same Q. Independent arm outcomes disagree
    # anyway, so realized disagreement does not identify latent ranking value.
    p = F(1, 2)
    disagreement = 2*p*(1-p)
    assert disagreement == F(1, 2)
    rows = [stopped_samples(p) for p in (F(1,20), F(1,5), F(1,2), F(4,5))]
    assert F(rows[1]['bias']) > 0
    assert F(rows[-1]['bias']) < 0
    result = dict(passed=True, actor_API_VM_calls=0,
        independent_arm_counterexample=dict(all_candidates_current_Q='1/2',
            latent_candidate_Q_gap='0', perfect_ranking_gain='0',
            observed_independent_arm_disagreement=str(disagreement),
            consequence='Realized cross-arm disagreement is not an estimator of latent within-pool Q difference.'),
        outcome_adaptive_stop_cases=rows,
        adaptation_scope='Stopping bias concerns the stopped empirical fraction. It does not prove every conditional class-density estimator is biased; such estimators require their own inclusion/target argument.',
        teacher_member_fraction_is_not_verified_success_rate=True,
        planned_comparison_output_upper_bounds=dict(original48_fixed_trials=48*8192,
            proposed100_branches=100*8192,
            proposed_to_original_budget_ratio=str(F(100,48))),
        interpretation='Partner strategy is not accepted for launch: actual pools independent; source nonmembers unknown; task net-computation gate already explored and needs compatible intervention labels. No claim that20groups suffice or that label-adaptive data estimate deployment common-resource Q.')
    path=ROOT/'artifacts/round28_external_stratification_exact_review_20261012.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
