"""Exact checks for task-conditional source ratios; no actor or labels read."""
from fractions import Fraction as F
import json
from pathlib import Path


def verify():
    # Author-selected and all sources overlap; all is not verified failure.
    p = [F(1, 2), F(1, 2)]
    membership = [F(4, 5), F(1, 5)]
    normalizer = sum(a*b for a, b in zip(p, membership))
    positive = [a*b/normalizer for a, b in zip(p, membership)]
    source_probability = [q/(q+r) for q, r in zip(positive, p)]
    ratio = [d/(1-d) for d in source_probability]
    assert ratio == [q/r for q, r in zip(positive, p)]
    assert ratio == [m/normalizer for m in membership]
    recovered = [r*w for r, w in zip(p, ratio)]
    assert recovered == positive

    # The task-only normalizer cancels between heads of the same task.
    assert ratio[1]/ratio[0] == membership[1]/membership[0]

    # Barker with an always-other proposal on exactly two paid indexes
    # has identical rows, hence one update samples the conditional target.
    w = [F(2), F(7)]
    target = [v/sum(w) for v in w]
    alpha01 = w[1]/sum(w)
    alpha10 = w[0]/sum(w)
    kernel = [[1-alpha01, alpha01], [alpha10, 1-alpha10]]
    assert kernel == [target, target]
    assert target[0]*kernel[0][1] == target[1]*kernel[1][0]
    for initial in ([F(1), F(0)], [F(0), F(1)], [F(1, 2), F(1, 2)]):
        assert [sum(initial[i]*kernel[i][j] for i in range(2))
                for j in range(2)] == target

    # A perfect author/source ratio need not improve the current policy.
    # Reference teacher and current continuation values are different.
    teacher_value = [F(9, 10), F(1, 10)]
    current_value = [F(1, 10), F(9, 10)]
    current_baseline = sum(a*b for a, b in zip(p, current_value))
    selected_value = sum(a*b for a, b in zip(teacher_value, current_value))
    assert current_baseline == F(1, 2)
    assert selected_value == F(9, 50)
    assert selected_value-current_baseline == F(-8, 25)
    # Even exact current remaining-budget values can lose to a full-budget
    # one-head control: ranking gain must exceed the extra-head opportunity cost.
    current_pair = [F(1, 5), F(4, 5)]
    perfect_pair_target = [q/sum(current_pair) for q in current_pair]
    uniform_pair_value = sum(current_pair)/2
    perfect_pair_value = sum(p*q for p,q in zip(perfect_pair_target,current_pair))
    ranking_gain = (current_pair[1]-current_pair[0])**2/(2*sum(current_pair))
    assert perfect_pair_value-uniform_pair_value == ranking_gain == F(9,50)
    full_budget_control = F(7,10)
    opportunity_cost = full_budget_control-uniform_pair_value
    assert perfect_pair_value-full_budget_control == ranking_gain-opportunity_cost == F(-1,50)
    return dict(passed=True, actor_calls=0, VM_calls=0,
                source_overlap_preserved=True,
                source_classifier_optimal_probabilities=list(map(str, source_probability)),
                recovered_source_ratios=list(map(str, ratio)),
                two_index_barker_kernel=[[str(x) for x in row] for row in kernel],
                one_update_target=list(map(str, target)),
                perfect_teacher_ratio_current_gain=str(selected_value-current_baseline),
                exact_current_value_pair_ranking_gain=str(ranking_gain),
                extra_head_opportunity_cost=str(opportunity_cost),
                exact_current_value_fair_budget_gain=str(perfect_pair_value-full_budget_control),
                current_protocol_changed=False,
                scope='Exact source identity and two-index kernel only; no learned-ratio or current-success guarantee')


if __name__ == '__main__':
    output = Path('/cpfs01/pnx/power_agent/artifacts/task_source_ratio_heatbath_exact_checks_round27_20261012.json')
    result = verify()
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
