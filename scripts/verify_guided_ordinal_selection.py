"""Pure ordinal best-of-two: value-weighted error, protected support, cost limits."""
import json

import numpy as np

from scripts.run_research_expanded_boundary import ROOT
from scripts.verify_pairwise_policy_transport import transition


def hard_update(prior, odds, protected=()):
    eligible=np.ones((len(prior),len(prior)),dtype=bool)
    for index in protected:
        eligible[index,:]=False;eligible[:,index]=False
    kernel=(odds>=0)*eligible*prior[None,:]
    np.fill_diagonal(kernel,0.)
    np.fill_diagonal(kernel,1-kernel.sum(axis=1))
    return prior@kernel,eligible


def identity(prior,values,odds,protected=()):
    updated,eligible=hard_update(prior,odds,protected)
    gaps=values[None,:]-values[:,None]
    weights=prior[:,None]*prior[None,:]*abs(gaps)*eligible
    total=float(weights.sum())
    correctness=(1+np.sign(odds)*np.sign(gaps))/2
    accuracy=float((weights*correctness).sum()/total) if total else .5
    gain=float((updated-prior)@values)
    return dict(gain=gain,weighted_gap_mass=total,value_weighted_direction_accuracy=accuracy,
        identity_error=abs(gain-total*(accuracy-.5)))


def main():
    rng=np.random.default_rng(2026101116);maximum_error=maximum_oracle_error=0.
    oracle_hard_minus_soft=[]
    for _ in range(1024):
        p=rng.dirichlet(np.ones(7));values=rng.random(7)
        gap=values[None,:]-values[:,None]
        noise=rng.normal(0,1.,(7,7));odds=gap+(noise-noise.T)/2
        result=identity(p,values,odds,[6]);maximum_error=max(maximum_error,result['identity_error'])
        oracle=identity(p,values,gap,[6])
        maximum_oracle_error=max(maximum_oracle_error,abs(oracle['gain']-.5*oracle['weighted_gap_mass']))
        soft=p@transition(p,p,4*gap,protected=[6])
        difference=oracle['gain']-float((soft-p)@values)
        oracle_hard_minus_soft.append(difference)
    p=np.array([.495,.495]+[.0001]*100);values=np.array([0.,1.]+list(np.linspace(.001,.999,100)))
    odds=values[None,:]-values[:,None]
    odds[0,1]=-1.;odds[1,0]=1.
    counterexample=identity(p,values,odds)
    counterexample['unweighted_pair_accuracy']=1-1/(102*101/2)
    assert counterexample['gain']<0 and counterexample['unweighted_pair_accuracy']>.999
    assert max(maximum_error,maximum_oracle_error)<1e-12
    assert min(oracle_hard_minus_soft)>-1e-12
    needle=[]
    for horizon in [8,16,24,40]:
        baseline=.5**horizon
        one_soft=1.
        for t in range(horizon):
            # Success requires every committed action to be the good bit.
            # Q_g(good)=.5**remaining under the original continuation policy.
            continuation=.5**(horizon-t-1)
            one_soft*=.5+.25*(-np.expm1(-4*continuation))
        hard=.75**horizon
        tilted=baseline*np.exp(4)/(1+baseline*np.expm1(4))
        needle.append(dict(horizon=horizon,original_success=baseline,
            one_update_exp4_oracle_Q_success=float(one_soft),
            one_update_hard_oracle_direction_success=hard,
            complete_trajectory_exp4_success=float(tilted),
            oracle_best_of_two_complete_trajectories=baseline*(2-baseline),
            hard_relative_success=hard/baseline))
    out=dict(passed=True,distributions=1024,maximum_weighted_error_identity_error=maximum_error,
        maximum_oracle_best_of_two_identity_error=maximum_oracle_error,
        minimum_oracle_hard_minus_soft_gain=min(oracle_hard_minus_soft),counterexample=counterexample,
        needle_trajectory=needle,
        identity='G_hard=D*(weighted_direction_accuracy-1/2), where D=sum_xy p_g(x)p_g(y)|Q_g(y)-Q_g(x)| on the eligible pair support.',
        oracle_gain='G_hard=D/2. With full support, E[max(Q_g(X),Q_g(Y))]-E[Q_g(X)]=E|Q_g(X)-Q_g(Y)|/2.',
        scope='Conditional finite oracle audit; an exploratory hard-selection v11 pilot is deployed. Correct ordinal ranking gives the largest pairwise one-update oracle gain, '
            'but hard selection amplifies both correct and wrong directions; real critic reliability and search costs remain unknown. '
            'Needle examples assume an oracle direction at every eligible state; computing that oracle is not free. '
            'Hard raw-reward improvement is not exp4 KL-objective optimality or arbitrary-RL equivalence.',
        benchmark_gain_claim=False)
    path=ROOT/'artifacts/guided_ordinal_selection_math_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':
    main()
