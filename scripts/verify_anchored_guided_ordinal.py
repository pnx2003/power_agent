"""Conditional guided-reasoning oracle improvement and its mixing limitation."""
import json

import numpy as np

from scripts.run_research_expanded_boundary import ROOT
from scripts.verify_guided_ordinal_selection import hard_update, identity
from scripts.verify_pairwise_policy_transport import value, transition


def main():
    rng = np.random.default_rng(2026101117)
    maximum_identity_error = maximum_neutral_error = 0.
    minimum_gain = 1.
    for _ in range(1024):
        reasoning = rng.dirichlet(np.ones(4))
        conditional = rng.dirichlet(np.ones(7), size=4)
        values = rng.random((4,7))
        gain = predicted = 0.
        for z in range(4):
            gap = values[z][None,:]-values[z][:,None]
            noise = rng.normal(size=(7,7))
            odds = gap+(noise-noise.T)/2
            result = identity(conditional[z],values[z],odds,protected=[6])
            gain += reasoning[z]*result['gain']
            predicted += reasoning[z]*result['weighted_gap_mass']*(result['value_weighted_direction_accuracy']-.5)
            oracle, _ = hard_update(conditional[z],gap,protected=[6])
            minimum_gain = min(minimum_gain,float((oracle-conditional[z])@values[z]))
            neutral = transition(conditional[z],conditional[z],np.zeros((7,7)),protected=[6])
            maximum_neutral_error = max(maximum_neutral_error,float(abs(conditional[z]@neutral-conditional[z]).max()))
        maximum_identity_error = max(maximum_identity_error,abs(gain-predicted))
    minimum_causal_gain = 1.
    for _ in range(128):
        h,s,z,a = 4,5,3,5
        dynamics = rng.dirichlet(np.ones(s),size=(h,s,z*a))
        reasoning = rng.dirichlet(np.ones(z),size=(h,s))
        conditional = rng.dirichlet(np.ones(a),size=(h,s,z))
        guided = (reasoning[:,:,:,None]*conditional).reshape(h,s,z*a)
        terminal = rng.integers(0,2,s)
        original_value = value(guided,dynamics,terminal)
        new = np.zeros_like(guided)
        for t in range(h):
            q = np.einsum('sak,k->sa',dynamics[t],original_value[t+1]).reshape(s,z,a)
            for state in range(s):
                for reason in range(z):
                    gap = q[state,reason][None,:]-q[state,reason][:,None]
                    updated,_ = hard_update(conditional[t,state,reason],gap,protected=[a-1])
                    new[t,state,reason*a:(reason+1)*a] = reasoning[t,state,reason]*updated
        minimum_causal_gain = min(minimum_causal_gain,float((value(new,dynamics,terminal)-original_value).min()))
    prior = np.array([.9,.1]); rewards = np.array([0.,1.])
    full,_ = hard_update(prior,rewards[None,:]-rewards[:,None])
    locked = dict(guided_reward=.1,anchored_oracle_reward=.1,
        full_response_oracle_reward=float(full@rewards),
        explanation='Two reasoning modes each have a single suffix; no within-reasoning variation can repair the bad mode.')
    assert max(maximum_identity_error,maximum_neutral_error)<1e-12
    assert min(minimum_gain,minimum_causal_gain)>-1e-12
    assert locked['full_response_oracle_reward']>locked['anchored_oracle_reward']
    out = dict(passed=True,conditional_distributions=1024,stochastic_mdps=128,
        maximum_conditional_weighted_identity_error=maximum_identity_error,
        maximum_neutral_marginal_error=maximum_neutral_error,
        minimum_oracle_local_gain=minimum_gain,minimum_oracle_causal_value_gain=minimum_causal_gain,
        reasoning_lock_counterexample=locked,
        identity='G_anchor=sum_z p_g(z) D_z (value_weighted_direction_accuracy_z-1/2).',
        density='Same guided suffix law conditional on identical retained guided token prefix; density correction cancels on the protected eligible support.',
        usage='Reused prefix IDs contribute to prompt/input use, not new returned output. Newly generated suffix and two critic echoes are charged.',
        scope='Oracle improvement is conditional on true guided continuation ranking and unchanged environment/resources. '
            'Anchoring cannot change the sampled reasoning marginal, and does not dominate full-response selection. '
            'No deployed critic accuracy, real cost saving or benchmark gain follows from these finite audits.',
        benchmark_gain_claim=False)
    path=ROOT/'artifacts/anchored_guided_ordinal_math_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
