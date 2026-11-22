"""Enumerate two-decision MDPs: fixed-environment IS and reward goals differ."""
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path


def optimal(base, continuation_second_moment):
    weights = [p * math.sqrt(v) for p, v in zip(base, continuation_second_moment)]
    total = sum(weights)
    if total == 0:
        return list(base), 0.
    return [w / total for w in weights], total * total


def second_moment(base, proposal, values):
    return sum(p * p * v / q for p, q, v in zip(base, proposal, values) if v != 0)


def main():
    rng = random.Random(2026102901)
    errors = []
    grid_gaps = []
    successes = []
    for _ in range(100):
        initial_p = [rng.uniform(.1, .9)]
        initial_p.append(1 - initial_p[0])
        transitions = [rng.uniform(.05, .95) for _ in range(2)]
        state_p = [[rng.uniform(.1, .9)] for _ in range(2)]
        for probabilities in state_p:
            probabilities.append(1 - probabilities[0])
        terminal_success = [[rng.uniform(.02, .98) for _ in range(2)] for _ in range(2)]
        state_q, state_v = zip(*(optimal(p, r) for p, r in zip(state_p, terminal_success)))
        root_values = [t * state_v[0] + (1 - t) * state_v[1] for t in transitions]
        root_q, root_v = optimal(initial_p, root_values)
        target = first = second = sampled_success = 0.
        for action in range(2):
            for state in range(2):
                environment = transitions[action] if state == 0 else 1 - transitions[action]
                for next_action in range(2):
                    for reward in (0, 1):
                        r = terminal_success[state][next_action]
                        outcome = r if reward else 1 - r
                        p = initial_p[action] * environment * state_p[state][next_action] * outcome
                        q = root_q[action] * environment * state_q[state][next_action] * outcome
                        # Environment factors cancel; both policies keep the same physical law.
                        weight = initial_p[action] / root_q[action] * state_p[state][next_action] / state_q[state][next_action]
                        target += p * reward
                        first += q * weight * reward
                        second += q * (weight * reward) ** 2
                        sampled_success += q * reward
        errors.append(max(abs(first - target), abs(second - root_v)))
        # For a binary reward, the oracle minimum second moment <= base mean.
        # Cauchy then gives proposal success >= mean^2 / second moment >= mean.
        assert root_v <= target + 1e-12
        assert sampled_success + 1e-12 >= target * target / root_v >= target - 1e-12
        for base, values in [(initial_p, root_values), *zip(state_p, terminal_success)]:
            _, minimum = optimal(base, values)
            grid_minimum = min(second_moment(base, [i / 1000, 1 - i / 1000], values)
                               for i in range(1, 1000))
            grid_gaps.append(grid_minimum - minimum)
        successes.append(dict(base=target, proposal=sampled_success, estimator_variance=second-target*target))
    assert max(errors) < 1e-12
    assert min(grid_gaps) >= -1e-12
    assert optimal([.5, .5], [0., 0.]) == ([.5, .5], 0.)
    zero_proposal, zero_value = optimal([.5, .5], [0., .25])
    assert zero_proposal == [0., 1.] and zero_value == .0625
    assert second_moment([.5, .5], zero_proposal, [0., .25]) == zero_value
    base = [.5, .5]
    reward = [.1, .9]
    proposal, minimum = optimal(base, reward)
    success_tilt = [.1, .9]
    one_step = dict(reference_success=.5, optimal_IS_proposal=proposal,
                    optimal_IS_second_moment=minimum,
                    optimal_IS_sampled_success=sum(q*r for q, r in zip(proposal, reward)),
                    success_conditioned_action_proposal=success_tilt,
                    success_tilt_second_moment=second_moment(base, success_tilt, reward),
                    success_tilt_sampled_success=sum(q*r for q, r in zip(success_tilt, reward)),
                    globally_success_conditioned_zero_variance_is_not_executable_with_fixed_environment=True)
    assert abs(minimum-.4) < 1e-12 and proposal == [.25, .75]
    report = dict(at=datetime.now(timezone.utc).isoformat(), passed=True,
                  actual_enumerated_two_decision_MDPs=100, paths_per_MDP=16,
                  max_unbiasedness_or_Bellman_error=max(errors), min_grid_minus_optimum=min(grid_gaps),
                  zero_continuation_cases_passed=True,
                  oracle_binary_reward_success_nondecrease_checked=True,
                  binary_reward_bound='Pr_q(R=1) >= Z^2/E_q[(WR)^2] >= Z when the second moment <= Z and E_q[WR]=Z.',
                  one_step_counterexample=one_step, model_calls=0, VM_calls=0,
                  claim_scope='Finite known-probability examples and algebra; no learned critic calibration or benchmark gain.',
                  RL_actor_updated=False,
                  recursion='V_t(h)=(sum_a p0(a|h)*sqrt(E_P[V_(t+1)(h,a,o)]))^2; V_T=R^2',
                  action_proposal='q*(a|h) proportional to p0(a|h)*sqrt(E_P[V_(t+1)(h,a,o)])')
    destination = Path(__file__).resolve().parents[1] / 'artifacts/fixed_environment_importance_proposal_math_round29_20261012.json'
    destination.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
