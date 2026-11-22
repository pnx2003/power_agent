"""Oracle ordinal improvement permits arbitrary proposals and sample-dependent gates."""
import json

import numpy as np

from scripts.run_research_expanded_boundary import ROOT
from scripts.verify_pairwise_policy_transport import value


def gated_update(prior, proposal, gate, preference, protected=()):
    eligible=np.ones((len(prior),len(prior)),dtype=bool)
    for index in protected:
        eligible[index,:]=False;eligible[:,index]=False
    kernel=gate[:,None]*proposal[None,:]*(preference>=0)*eligible
    np.fill_diagonal(kernel,0.)
    np.fill_diagonal(kernel,1-kernel.sum(axis=1))
    return prior@kernel,eligible


def main():
    rng=np.random.default_rng(2026101118)
    maximum_identity_error=0.;minimum_oracle_gain=1.;minimum_bound_slack=1.
    for _ in range(1024):
        p=rng.dirichlet(np.ones(7));q=rng.dirichlet(np.ones(7))
        gate=rng.random(7);values=rng.random(7)
        gap=values[None,:]-values[:,None]
        oracle,eligible=gated_update(p,q,gate,gap,protected=[6])
        ideal_gain=float((oracle-p)@values)
        weights=p[:,None]*gate[:,None]*q[None,:]*eligible
        expected=float(np.sum(weights*np.maximum(gap,0)))
        maximum_identity_error=max(maximum_identity_error,abs(ideal_gain-expected))
        minimum_oracle_gain=min(minimum_oracle_gain,ideal_gain)
        epsilon=float(rng.uniform(.001,.3))
        approximate=np.clip(values+rng.uniform(-epsilon,epsilon,7),0.,1.)
        estimated,_=gated_update(p,q,gate,approximate[None,:]-approximate[:,None],protected=[6])
        actual_gain=float((estimated-p)@values)
        lower_bound=ideal_gain-2*epsilon*float(p@gate)
        minimum_bound_slack=min(minimum_bound_slack,actual_gain-lower_bound)
    minimum_causal_gain=1.
    for _ in range(128):
        h,s,a=4,5,7
        dynamics=rng.dirichlet(np.ones(s),size=(h,s,a))
        prior=rng.dirichlet(np.ones(a),size=(h,s));proposal=rng.dirichlet(np.ones(a),size=(h,s))
        gate=rng.random((h,s,a));terminal=rng.integers(0,2,s)
        old_value=value(prior,dynamics,terminal);new=np.zeros_like(prior)
        for t in range(h):
            q0=np.einsum('sak,k->sa',dynamics[t],old_value[t+1])
            for state in range(s):
                new[t,state],_=gated_update(prior[t,state],proposal[t,state],gate[t,state],
                    q0[state][None,:]-q0[state][:,None],protected=[6])
        minimum_causal_gain=min(minimum_causal_gain,float((value(new,dynamics,terminal)-old_value).min()))
    p=np.array([.5,.5]);q=p.copy();gate=np.array([1.,0.])
    neutral,_=gated_update(p,q,gate,np.zeros((2,2)))
    assert np.allclose(neutral,[.25,.75])
    assert maximum_identity_error<1e-12
    assert min(minimum_oracle_gain,minimum_causal_gain,minimum_bound_slack)>-1e-12
    out=dict(passed=True,distributions=1024,stochastic_mdps=128,
        maximum_oracle_advantage_identity_error=maximum_identity_error,
        minimum_oracle_advantage=minimum_oracle_gain,
        minimum_oracle_causal_value_gain=minimum_causal_gain,
        minimum_uniform_value_error_bound_slack=minimum_bound_slack,
        neutral_counterexample=dict(prior=p.tolist(),primary_dependent_gate=gate.tolist(),
            neutral_output=neutral.tolist(),neutral_invariance_claim=False),
        identity='G_oracle=sum_xy p(x)r(x)q(y) eligible(x,y) [Q(y)-Q(x)]_+.',
        error_bound='If |Qhat-Q|<=epsilon for every eligible action, G_estimated>=G_oracle-2*epsilon*E_p[r(X)].',
        distinction='Pointwise higher-Q selection needs no density correction for an arbitrary q or a primary-dependent search gate. '
            'This is a one-update greedy improvement claim, not preservation of a finite-temperature Gibbs target.',
        implementation_scope='v13 uses guided q and the observable primary task_complete declaration as r(X); '
            'it does not deploy arbitrary experience-only q or fit Qhat. The finite uniform-error bound does not validate a real pairwise LLM.',
        scope='Same-resource true continuation Q and fixed environment required. Search cost and current critic reliability remain unknown. '
            'A primary-dependent gate breaks the neutral invariance generally; no exact general MH posterior claim.',
        benchmark_gain_claim=False)
    path=ROOT/'artifacts/gated_ordinal_improvement_math_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':
    main()
