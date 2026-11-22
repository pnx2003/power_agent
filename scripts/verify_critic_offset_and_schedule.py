"""Ranking error, additive calibration offsets, and pre-response MH gates."""
import json
from pathlib import Path

import numpy as np

from scripts.verify_soft_policy_mh_improvement import kernel, kl


def main():
    rng = np.random.default_rng(2026101110)
    maximum_offset_error = maximum_bound_violation = maximum_reward_bound_violation = 0.
    maximum_monotone_identity_error = 0.
    minimum_monotone_gain = 1.
    comparisons = 0
    for _ in range(512):
        p = rng.dirichlet(np.ones(6))
        memory = rng.dirichlet(np.ones(6))
        q = rng.random(6)
        error = rng.uniform(-.2, .2, 6)
        estimate = q + error
        oscillation = float(np.ptp(error))
        for lam in [.5, 2., 4., 16.]:
            k = kernel(p, memory, estimate-estimate.max(), lam)
            shifted = estimate + rng.uniform(-100., 100.)
            shifted_kernel = kernel(p, memory, shifted-shifted.max(), lam)
            maximum_offset_error = max(maximum_offset_error, float(abs(k-shifted_kernel).max()))
            mu = p.copy()
            for _step in range(8):
                mu = mu @ k
                tv = .5*float(abs(mu-p).sum())
                regularized_gain = float((mu-p)@q)-kl(mu, p)/lam
                maximum_bound_violation = max(maximum_bound_violation,
                                              -oscillation*tv-regularized_gain)
                maximum_reward_bound_violation = max(maximum_reward_bound_violation,
                                                     -lam*oscillation**2/8-float((mu-p)@q))
                comparisons += 1
            for monotone_score in [q, q*q, np.log1p(q)]:
                km = kernel(p, memory, monotone_score-monotone_score.max(), lam)
                h = np.exp(lam*(monotone_score-monotone_score.max()))
                target = p*h/(p@h)
                for steps in [1, 2, 8]:
                    transition = np.linalg.matrix_power(km, steps)
                    flow = target[:, None]*transition
                    ratio = p/target
                    identity = .5*float(np.sum(flow*(ratio[:, None]-ratio[None, :])
                                               *(q[None, :]-q[:, None])))
                    gain = float((p@transition-p)@q)
                    maximum_monotone_identity_error = max(maximum_monotone_identity_error, abs(gain-identity))
                    minimum_monotone_gain = min(minimum_monotone_gain, gain)
    assert maximum_offset_error < 1e-11
    assert max(maximum_bound_violation, maximum_reward_bound_violation,
               maximum_monotone_identity_error) < 1e-11
    assert minimum_monotone_gain > -1e-11
    target = np.array([.3, .7])
    reversible = np.array([[.3, .7], [.3, .7]])
    response_dependent_gate = reversible.copy()
    response_dependent_gate[1] = [0., 1.]
    gate_error = float(abs(target@response_dependent_gate-target).max())
    assert gate_error > .1
    report = dict(distributions=512, approximate_bound_comparisons=comparisons,
        maximum_additive_offset_kernel_difference=maximum_offset_error,
        maximum_oscillation_tv_regularized_bound_violation=maximum_bound_violation,
        maximum_quadratic_reward_bound_violation=maximum_reward_bound_violation,
        maximum_monotone_reward_identity_error=maximum_monotone_identity_error,
        minimum_monotone_reward_gain=minimum_monotone_gain,
        claims=[
            'A state-only additive offset cancels from an exponential-score MH target and acceptance ratios.',
            'For a fixed exp(lambda*Qhat) target started at p0, true local regularized advantage is at least -osc(Qhat-Q0)*TV(mu,p0).',
            'Pinsker implies true unregularized local advantage is at least -lambda*osc(Qhat-Q0)^2/8.',
            'For any reversible kernel and finite number of steps from p0, a monotone potential of true Q0 gives nonnegative original-policy expected reward advantage.',
            'A gate frozen from incoming history selects either the same invariant kernel or identity; a gate based on the sampled incumbent can break stationarity.'
        ], response_dependent_gate_counterexample_stationarity_error=gate_error,
        limits='No claim that deployed scores are monotone in Q0 or meet a uniform error bound. '
               'Across-task calibration diagnostics do not establish within-prefix ranking. '
               'MGF is not invariant to additive Q offsets, unlike the exp(lambda*Q) target. '
               'Real generation cost and response-dependent deadlines remain outside this ideal kernel audit.',
        benchmark_gain_claim=False)
    path = Path('/cpfs01/pnx/power_agent/artifacts/critic_offset_schedule_math_20261011.json')
    path.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
