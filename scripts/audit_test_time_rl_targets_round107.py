"""Exact finite-state checks of sampling targets; no model calls or environments."""
import itertools
import json
import math
from pathlib import Path

ROOT = Path('/cpfs01/pnx/power_agent')


def normalize(values):
    total = sum(values)
    return [x / total for x in values]


def tv(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) / 2


def multiply(vector, matrix):
    return [sum(vector[i] * matrix[i][j] for i in range(len(vector))) for j in range(len(vector))]


def sbon_exact(base, reward, beta, n):
    tilted = [math.exp(beta * r) for r in reward]
    output = [0.] * 3
    for a in range(n + 1):
        for b in range(n - a + 1):
            counts = [a, b, n - a - b]
            logp = math.lgamma(n + 1) - sum(math.lgamma(c + 1) for c in counts)
            logp += sum(c * math.log(p) for c, p in zip(counts, base))
            probability = math.exp(logp)
            denominator = sum(c * w for c, w in zip(counts, tilted))
            for j in range(3):
                output[j] += probability * counts[j] * tilted[j] / denominator
    return output


def independence_mh(base, target):
    matrix = [[0.] * len(base) for _ in base]
    for x in range(len(base)):
        for y, probability in enumerate(base):
            accept = min(1., target[y] * base[x] / (target[x] * base[y]))
            matrix[x][y] += probability * accept
            matrix[x][x] += probability * (1 - accept)
    return matrix


def mtm_kernel(base, target, naive=False):
    matrix = [[0.] * len(base) for _ in base]
    importance = [p / q for p, q in zip(target, base)]
    for x in range(len(base)):
        for ys in itertools.product(range(len(base)), repeat=2):
            probability = math.prod(base[y] for y in ys)
            weights = [importance[y] / importance[x] for y in ys]
            if naive:
                selection = [int(j == max(range(2), key=lambda i: weights[i])) for j in range(2)]
            else:
                selection = normalize(weights)
            for j, y in enumerate(ys):
                accept = min(1., weights[j]) if naive else min(1., sum(weights) / (sum(weights) - weights[j] + 1))
                matrix[x][y] += probability * selection[j] * accept
                matrix[x][x] += probability * selection[j] * (1 - accept)
    return matrix


def main():
    # Two first-step choices, each followed by two terminal outcomes.
    p = [.45, .05, .05, .45]
    reward = [0., 1., 1., 1.]
    beta = 1.5
    target = normalize([x * math.exp(beta * r) for x, r in zip(p, reward)])
    conditional_a = normalize([.9, .1 * math.exp(beta)])
    local = [.5 * conditional_a[0], .5 * conditional_a[1], .05, .45]
    h_a, h_b = .9 + .1 * math.exp(beta), math.exp(beta)
    first = normalize([.5 * h_a, .5 * h_b])
    future_corrected = [first[0] * conditional_a[0], first[0] * conditional_a[1], first[1] * .1, first[1] * .9]
    assert tv(target, future_corrected) < 1e-14 and tv(target, local) > .1

    base, rewards, beta = [.8, .15, .05], [0., .5, 1.], 4.
    gibbs = normalize([p * math.exp(beta * r) for p, r in zip(base, rewards)])
    samples = []
    for n in [2, 4, 8, 16, 32, 64]:
        soft = sbon_exact(base, rewards, beta, n)
        hard = [.8**n, .95**n - .8**n, 1 - .95**n]
        assert abs(sum(soft) - 1) < 1e-12
        samples.append(dict(n=n, soft=soft, hard=hard, soft_TV_to_Gibbs=tv(soft, gibbs),
                            hard_TV_to_Gibbs=tv(hard, gibbs), best_response_coverage_ceiling=1 - .95**n))
    assert samples[0]['best_response_coverage_ceiling'] < gibbs[-1]
    assert samples[-1]['soft_TV_to_Gibbs'] < samples[0]['soft_TV_to_Gibbs']

    mh = independence_mh(base, gibbs)
    one_step = multiply(base, mh)
    assert tv(multiply(gibbs, mh), gibbs) < 1e-14 and tv(one_step, gibbs) > .1
    mtm, naive = mtm_kernel(base, gibbs), mtm_kernel(base, gibbs, naive=True)
    mtm_error = tv(multiply(gibbs, mtm), gibbs)
    naive_error = tv(multiply(gibbs, naive), gibbs)
    assert mtm_error < 1e-14 and naive_error > .01

    # A chi-square regularized RL optimum has a clipped affine density ratio.
    strength = .4
    left, right = -2., max(rewards)
    for _ in range(100):
        midpoint = (left + right) / 2
        mass = sum(p * max(0., (r - midpoint) / strength) for p, r in zip(base, rewards))
        if mass > 1:
            left = midpoint
        else:
            right = midpoint
    threshold = (left + right) / 2
    chi = [p * max(0., (r - threshold) / strength) for p, r in zip(base, rewards)]
    assert abs(sum(chi) - 1) < 1e-14
    kkt = max(abs(r - strength * q / p - threshold) for p, q, r in zip(base, chi, rewards) if q > 0)
    assert kkt < 1e-14

    # Identical mean returns can have different exponential moments.
    soft_values = [math.exp(2 * .5), .5 * (1 + math.exp(2))]
    output = dict(scope='Constructed finite-state identities and counterexamples, not Qwen performance.',
        model_calls=0, GPU_calls=0, VM_sessions=0,
        future_value=dict(target=target, local_terminal_tilting=local, corrected=future_corrected,
                          local_TV=tv(target, local), corrected_TV=tv(target, future_corrected)),
        reward_distribution=dict(equal_mean_returns=[.5, .5], exponential_moments=soft_values,
                                 correct_equal_prior_policy=normalize(soft_values), exp_of_mean_policy=[.5, .5]),
        finite_pool=dict(base=base, reward=rewards, beta=beta, Gibbs=gibbs, results=samples),
        MH=dict(after_one_update=one_step, one_update_TV=tv(one_step, gibbs),
                invariant_TV=tv(multiply(gibbs, mh), gibbs)),
        multiple_try=dict(shared_pool_independent_MTM_invariant_TV=mtm_error,
                          best_of_two_then_ordinary_MH_invariant_TV=naive_error,
                          scope='Fixed independent proposal. Does not validate state-dependent entropy cuts or gates.'),
        chi_square=dict(strength=strength, normalizer=threshold, target=chi, KKT_residual=kkt,
                        target_is_not_KL_Gibbs=True),
        reasoning_paraphrases=dict(base_correct_mass=.6,
            joint_text_power2_correct_mass=(10 * .06**2) / (10 * .06**2 + .4**2),
            semantic_marginal_power2_correct_mass=.6**2 / (.6**2 + .4**2)),
        current_MH_at_observed_median_score_gap=dict(median_gap=.05334529630590484,
            lower_proposal_acceptance=math.exp(-2 * .05334529630590484),
            higher_candidate_selection_after_random_order=1 - .5 * math.exp(-2 * .05334529630590484)))
    path = ROOT / 'artifacts/test_time_RL_distribution_audit_round107_20261015.json'
    path.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
