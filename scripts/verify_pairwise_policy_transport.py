"""One-step causal improvement from reciprocal ordinal preferences.

No global Bradley--Terry potential or MH stationary-density claim is needed
for the one-step reward-flow identity. Deployed preferences remain proxies.
"""
import json
from pathlib import Path

import numpy as np


def transition(prior, proposal, preference_log_odds, protected=None):
    n = len(prior)
    k = np.eye(n)
    protected = set(protected or [])
    for x in range(n):
        for y in range(n):
            if x == y or x in protected or y in protected:
                continue
            value_accept = min(1., np.exp(preference_log_odds[x, y]))
            density_accept = min(1., prior[y]*proposal[x]/(prior[x]*proposal[y]))
            k[x, y] = proposal[y]*value_accept*density_accept
            k[x, x] -= k[x, y]
    return k


def reward_flow_identity(prior, k, value):
    flow = prior[:, None]*k
    return .5*float(np.sum((flow-flow.T)*(value[None, :]-value[:, None])))


def value(policy, dynamics, terminal):
    horizon, states, _ = policy.shape
    out = np.zeros((horizon+1, states))
    out[-1] = terminal
    for t in range(horizon-1, -1, -1):
        q = np.einsum('sak,k->sa', dynamics[t], out[t+1])
        out[t] = np.sum(policy[t]*q, axis=1)
    return out


def main():
    rng = np.random.default_rng(2026101111)
    max_identity = max_reciprocal_flow = 0.
    minimum_gain = 1.
    for _ in range(1024):
        p = rng.dirichlet(np.ones(6))
        q = rng.dirichlet(np.ones(6))
        reward = rng.random(6)
        noise = rng.uniform(.1, 3., (6, 6))
        strength = (noise+noise.T)/2
        preference = strength*(reward[None, :]-reward[:, None])
        k = transition(p, q, preference, protected=[5])
        gain = float((p@k-p)@reward)
        max_identity = max(max_identity, abs(gain-reward_flow_identity(p, k, reward)))
        flow = p[:, None]*k
        max_reciprocal_flow = max(max_reciprocal_flow,
            float(abs(flow-np.exp(preference)*flow.T).max()))
        minimum_gain = min(minimum_gain, gain)
        neutral = transition(p, q, np.zeros((6, 6)), protected=[5])
        assert abs(p@neutral-p).max() < 1e-12
    minimum_causal_gain = 1.
    for _ in range(128):
        h, s, a = 4, 5, 6
        dynamics = rng.dirichlet(np.ones(s), size=(h, s, a))
        prior = rng.dirichlet(np.ones(a), size=(h, s))
        proposal = rng.dirichlet(np.ones(a), size=(h, s))
        terminal = rng.integers(0, 2, s)
        original = value(prior, dynamics, terminal)
        new = np.zeros_like(prior)
        for t in range(h):
            q0 = np.einsum('sak,k->sa', dynamics[t], original[t+1])
            for state in range(s):
                gap = q0[state][None, :]-q0[state][:, None]
                weights = rng.uniform(.1, 3., (a, a))
                odds = gap*(weights+weights.T)/2
                new[t, state] = prior[t, state]@transition(prior[t, state], proposal[t, state], odds)
        improved = value(new, dynamics, terminal)
        minimum_causal_gain = min(minimum_causal_gain, float((improved-original).min()))
    # Cyclic preferences cannot be represented as differences of one scalar.
    cycle = np.array([[0., 1., -1.], [-1., 0., 1.], [1., -1., 0.]])
    p = np.array([.2, .3, .5])
    q = np.array([.4, .4, .2])
    k = transition(p, q, cycle)
    eigenvalues, eigenvectors = np.linalg.eig(k.T)
    stationary = eigenvectors[:, np.argmin(abs(eigenvalues-1))].real
    stationary /= stationary.sum()
    balance_residual = float(abs(stationary[:, None]*k-stationary[None, :]*k.T).max())
    assert balance_residual > .01
    binary_prior = np.array([.5, .5])
    correct_odds = np.array([[0., 1.], [-1., 0.]])
    correct_kernel = transition(binary_prior, binary_prior, correct_odds)
    wrong_kernel = transition(binary_prior, binary_prior, -correct_odds)
    small_gain = float((binary_prior@correct_kernel-binary_prior)@np.array([.5, .501]))
    large_loss = float((binary_prior@wrong_kernel-binary_prior)@np.array([0., 1.]))
    unweighted_high_accuracy_gain = (100*small_gain+large_loss)/101
    assert unweighted_high_accuracy_gain < 0
    assert max(max_identity, max_reciprocal_flow) < 1e-12
    assert min(minimum_gain, minimum_causal_gain) > -1e-12
    out = dict(distributions=1024, stochastic_mdps=128,
        max_one_step_reward_flow_identity_error=max_identity,
        max_prior_flow_odds_identity_error=max_reciprocal_flow,
        minimum_oracle_ordinal_one_step_gain=minimum_gain,
        minimum_oracle_ordinal_causal_value_gain=minimum_causal_gain,
        identity='DeltaQ = sum_x<y [p0(x)q(y)alpha(x,y)-p0(y)q(x)alpha(y,x)]*(Q0(y)-Q0(x)); forward_flow=exp(g(x,y))*reverse_flow',
        acceptance='alpha(x,y)=min(1,exp(g(x,y)))*min(1,p0(y)q(x)/(p0(x)q(y)))',
        claim='Antisymmetric g with sign agreeing with Q0(y)-Q0(x) gives one-step nonnegative original-policy advantage. Finite-horizon induction preserves the original stochastic environment law.',
        neutral_claim='With zero pair preference the kernel preserves p0.',
        cycle_counterexample=dict(sum_log_odds=3., stationary=stationary.tolist(),
            detailed_balance_residual=balance_residual),
        unweighted_accuracy_counterexample=dict(states=101, correct_pair_fraction=100/101,
            small_correct_value_gap=.001, large_wrong_value_gap=1.,
            average_true_advantage=unweighted_high_accuracy_gain),
        limits='Arbitrary pairwise preferences do not generally define a scalar potential or a reversible stationary target. '
               'The improvement claim starts at p0 and uses one transition per decision. '
               'No calibrated success probabilities are needed, but correct ordinal preferences are still required. '
               'No proof that an LLM meets that condition, no search-cost benefit claim, and no benchmark gain claim.',
        benchmark_gain_claim=False)
    Path('/cpfs01/pnx/power_agent/artifacts/pairwise_policy_transport_math_20261011.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
