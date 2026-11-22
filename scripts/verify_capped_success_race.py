"""Exact finite audits of a capped binary-success rejection race.

No language model or environment verifier is called. Oracle success coins are
explicit mathematical assumptions, not available online benchmark rewards.
"""
import itertools
import json
from pathlib import Path

import numpy as np


def verify():
    rng = np.random.default_rng(2026101118)
    rows = []
    for case in range(256):
        prior = rng.dirichlet(np.ones(3))
        q = rng.uniform(0., 1., 3)
        value = float(prior @ q)
        variance = float(prior @ ((q-value)**2))
        for strength in (0., 1., 4., 20.):
            coin = (1+strength*q)/(1+strength)
            rate = float(prior @ coin)
            reject = 1-rate
            target = prior*coin/rate
            for cap in (1, 2, 4, 8, 16):
                # Sum the probability of accepting action a at each attempt.
                accepted = sum(reject**j*prior*coin for j in range(cap))
                attempts = sum(reject**j for j in range(cap))
                for fallback in ('independent_reference', 'first_failed_candidate'):
                    if fallback == 'independent_reference':
                        law = accepted + reject**cap*prior
                        coefficient = 1-reject**cap
                    else:
                        # Joint probability of X1=a and all cap trials failing.
                        # This formula also covers reject=0 without division.
                        law = accepted + prior*(1-coin)*reject**(cap-1)
                        coefficient = 1-reject**(cap-1)
                    gain = float(law @ q)-value
                    expected_gain = coefficient*strength*variance/(1+strength*value)
                    assert np.isclose(law.sum(), 1.)
                    assert np.all(law >= -1e-14)
                    assert abs(gain-expected_gain) < 1e-12
                    mixture = coefficient*target+(1-coefficient)*prior
                    assert np.max(abs(law-mixture)) < 1e-12
                    rows.append(dict(case=case, strength=strength, cap=cap,
                        fallback=fallback, same_resource_gain=gain,
                        exact_gain=expected_gain, error=abs(gain-expected_gain),
                        expected_attempts=attempts,
                        expected_continuation_coin_calls=attempts*strength/(1+strength)))

    # Normalizing unbiased random weights is generally biased.
    fixed_q = (.1, .6)
    expected_normalized_second = 0.
    for first, second in itertools.product((0,1), repeat=2):
        probability = (fixed_q[0] if first else 1-fixed_q[0]) * (fixed_q[1] if second else 1-fixed_q[1])
        weights = (1+4*first, 1+4*second)
        expected_normalized_second += probability*weights[1]/sum(weights)
    normalized_expected_second = (1+4*fixed_q[1])/(2+4*sum(fixed_q))
    assert abs(expected_normalized_second-2/3) < 1e-12
    assert abs(normalized_expected_second-17/24) < 1e-12

    # At a wall-clock cap, the high-Q branch cannot finish its coin. Fast low-Q
    # accepted trials replace an independent reference fallback, producing loss.
    prior = np.array([.5,.5]); q = np.array([.2,.8]); strength = 4.
    coin = (1+strength*q)/(1+strength)
    completed = np.array([1.,0.])  # costs 1 and 3; deadline 1.
    # The immediate 1/(1+c) acceptance remains available for BOTH actions;
    # only the continuation-dependent component is censored by the deadline.
    accepted = prior*(1/(1+strength)+strength*q*completed/(1+strength))
    timed_law = accepted+(1-accepted.sum())*prior
    timed_gain = float(timed_law @ q - prior @ q)
    assert timed_gain < 0
    assert np.allclose(timed_law,[.54,.46])
    assert abs(timed_gain+.024) < 1e-12
    return dict(passed=True, exact_cases=len(rows),
        max_gain_identity_error=max(r['error'] for r in rows),
        random_weight_normalization_counterexample=dict(
            q=list(fixed_q), strength=4,
            expectation_of_normalized_random_second_weight=expected_normalized_second,
            normalized_expected_second_weight=normalized_expected_second),
        time_censoring_counterexample=dict(prior=prior.tolist(), q=q.tolist(),
            coin_completion_costs=[1,3], deadline=1,
            independent_reference_fallback_output=timed_law.tolist(), gain=timed_gain),
        assumptions='IID reference proposals at one fixed physical/history state; fresh conditionally unbiased binary continuation coins; fixed cap before outcomes; identical remaining-resource continuation target; independent fallback for the mixture identity.',
        limitations='The oracle coin assumption is not satisfied by an arbitrary public check or LLM judge. Benchmark hidden verifiers cannot be used online. No search or continuation cost is free; nonnegative gain is at a fixed continuation resource, not shared-budget deployment. This is a mathematical diagnostic, not an actor method improvement.',
        rows=rows)


if __name__ == '__main__':
    result = verify()
    Path('artifacts/capped_success_race_math_20261011.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'rows'}))
