"""Exact finite checks for net computation value, rather than paid-pair sorting.

No model, environment, learned scorer or benchmark result is simulated here.
The two observationally identical worlds show which reference is missing.
"""
import json
from pathlib import Path
import random

ROOT = Path('/cpfs01/pnx/power_agent')


def paid_pair_value(probabilities, paid_q, acceptance):
    return sum(px * py * ((1 - acceptance[x][y]) * paid_q[x] + acceptance[x][y] * paid_q[y])
               for x, px in enumerate(probabilities) for y, py in enumerate(probabilities))


def full_reference_value(probabilities, full_q):
    return sum(p * q for p, q in zip(probabilities, full_q, strict=True))


def joint_paid_labels(probabilities, paid_q):
    return {(x, y, rx, ry): px * py * (paid_q[x] if rx else 1 - paid_q[x]) *
            (paid_q[y] if ry else 1 - paid_q[y])
            for x, px in enumerate(probabilities) for y, py in enumerate(probabilities)
            for rx in (0, 1) for ry in (0, 1)}


def conditional_net_rows(probabilities, paid_q, full_q, acceptance):
    # Three conditionally independent Bernoulli suffixes in this example only.
    # The mean identity itself does not require independent suffix labels.
    for x, px in enumerate(probabilities):
        for y, py in enumerate(probabilities):
            for rx in (0, 1):
                for ry in (0, 1):
                    for rf in (0, 1):
                        weight = px * py * (paid_q[x] if rx else 1 - paid_q[x]) * \
                            (paid_q[y] if ry else 1 - paid_q[y]) * \
                            (full_q[x] if rf else 1 - full_q[x])
                        # Fractional A is its own independent selection coin.
                        mean_selected_reward = (1 - acceptance[x][y]) * rx + acceptance[x][y] * ry
                        yield x, y, weight, mean_selected_reward - rf


def check_case(probabilities, paid_q, acceptance, delta):
    full_q = [q + delta for q in paid_q]
    assert all(0 <= q <= 1 for q in full_q)
    selected = paid_pair_value(probabilities, paid_q, acceptance)
    reference = full_reference_value(probabilities, full_q)
    rows = list(conditional_net_rows(probabilities, paid_q, full_q, acceptance))
    direct = sum(w * d for _, _, w, d in rows)
    assert abs(direct - (selected - reference)) < 1e-12
    # The calibration inclusion probability is chosen from public candidate
    # identity before suffix rewards; it is never a function of D or reward.
    weighted = 0.
    for x, y, w, d in rows:
        rho = .15 + .1 * ((x + 2 * y) % 5)
        for included, pz in ((0, 1 - rho), (1, rho)):
            weighted += w * pz * included * d / rho
    assert abs(weighted - direct) < 1e-12
    return dict(selected_paid_value=selected, single_head_full_value=reference,
                net_gain=direct, unbiased_auxiliary_IPW_mean=weighted)


def main():
    rng = random.Random(2026102020)
    cases = []
    for index in range(256):
        raw = [rng.random() + .1 for _ in range(4)]
        probabilities = [p / sum(raw) for p in raw]
        paid_q = sorted(.15 + .5 * rng.random() for _ in range(4))
        oracle = [[float(paid_q[y] > paid_q[x]) for y in range(4)] for x in range(4)]
        improvement = paid_pair_value(probabilities, paid_q, oracle) - full_reference_value(probabilities, paid_q)
        room = 1 - max(paid_q)
        assert 0 < improvement < room
        low_delta = .4 * improvement
        high_delta = .5 * (improvement + room)
        observed1 = joint_paid_labels(probabilities, paid_q)
        observed2 = joint_paid_labels(probabilities, paid_q)
        assert observed1 == observed2
        low = check_case(probabilities, paid_q, oracle, low_delta)
        high = check_case(probabilities, paid_q, oracle, high_delta)
        assert low['net_gain'] > 0 and high['net_gain'] < 0
        # A pre-computation gate cannot condition on an unseen second head.
        per_x = [sum(probabilities[y] * ((1 - oracle[x][y]) * paid_q[x] +
                   oracle[x][y] * paid_q[y] - paid_q[x] - high_delta) for y in range(4))
                 for x in range(4)]
        gate = [float(v > 0) for v in per_x]
        gated_value = sum(probabilities[x] * ((paid_q[x] + high_delta) + gate[x] * per_x[x])
                          for x in range(4))
        ungated_reference = full_reference_value(probabilities, [q + high_delta for q in paid_q])
        exact_gate_gain = sum(probabilities[x] * max(0., per_x[x]) for x in range(4))
        assert abs(gated_value - ungated_reference - exact_gate_gain) < 1e-12
        cases.append(dict(case=index, observed_paid_pair_joint_law_identical=True,
                          same_paid_q=paid_q, world_low_opportunity_loss=low,
                          world_high_opportunity_loss=high, oracle_pre_Y_net_gate_gain=exact_gate_gain))

    probabilities = [1 / 3] * 3
    paid_q = [.1, .4, .7]
    acceptance = [[float(y > x) for y in range(3)] for x in range(3)]
    example = dict(low_loss=check_case(probabilities, paid_q, acceptance, .05),
                   high_loss=check_case(probabilities, paid_q, acceptance, .25),
                   observed_paid_q=paid_q,
                   resource_construction='L80/P10; head costs10,12,14: paid b42..50, one-head b56..60. Both worlds agree at b<=50 and differ monotonically at b>=56; interpolate between. All paid outputs/labels/resources are identical.')
    # Reward-dependent calibration fails even with logged average inclusion.
    selected_positive_only_ipw = .5 * 1 / .5
    true_net_mean = .5 * 1 + .5 * (-1)
    assert selected_positive_only_ipw != true_net_mean
    result = dict(passed=True,finite_cases=256,construction_example=example,
        result='Paid-pair label law alone cannot identify the sign of net same-budget gain or resource opportunity loss, even for oracle selection and monotone resource values.',
        direct_net_target='D=R_selected_paid-R_primary_full_reference; E[D|public pre-computation state] is net computation advantage for that fixed selector, proposal law, resource/deadline and reference.',
        valid_calibration='Selective auxiliary reference labels can recover E[D] by ZD/rho with positive reward-independent inclusion conditional on all selection features, fixed task-group weights and planned denominators.',
        unavailable_information='A gate used before paying for Y cannot use Y identity, its generation cost, or subsequent reward as its decision features. Integrate Y/cost under its declared conditional law.',
        reward_dependent_inclusion_counterexample=dict(actual_mean=true_net_mean,invalid_IPW=selected_positive_only_ipw),
        limitations='Finite probability identity/identifiability proof, not fitted Qwen gate or a benchmark gain. The base reference head law here is identical; historical unmatched base needs a separate proposal-law term. Calibration tails are auxiliary cost; missing inclusion/support is not silently fixed. No new actor or baseline trial launched.',
        rows=cases)
    out=ROOT/'artifacts/computation_gate_identifiability_math_20261011.json'
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':
    main()
