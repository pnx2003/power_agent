"""Finite checks for paid heads, symmetric resource targets and actual gain."""
import json
from pathlib import Path
import numpy as np


def sigmoid(x):
    return 1/(1+np.exp(-x))


def verify():
    rng=np.random.default_rng(2026101119)
    rows=[]
    for case in range(256):
        n=4
        raw=rng.uniform(.05,1,(n,n))
        # Exchangeable pairs suffice; independent heads are a special case.
        pair=raw+raw.T
        pair/=pair.sum()
        prior=pair.sum(axis=1)
        limit=100;prefix=10;scorer_reserve=3
        head=rng.integers(1,30,n)
        available=limit-prefix-head[:,None]-head[None,:]-scorer_reserve
        assert available.min()>=0
        intercept=rng.normal(0,2,n)
        slope=rng.uniform(.001,.06,n)
        qx=sigmoid(intercept[:,None]+slope[:,None]*available)
        qy=sigmoid(intercept[None,:]+slope[None,:]*available)
        delta=qy-qx
        score=rng.normal(0,2,n)
        f=score[None,:]-score[:,None]
        accept=np.where(f>0,1.,np.where(f<0,0.,.5))
        reference=float(np.sum(pair*qx))
        selected=float(np.sum(pair*((1-accept)*qx+accept*qy)))
        paired_gain=.5*float(np.sum(pair*(accept-accept.T)*delta))
        assert abs(selected-reference-paired_gain)<1e-12
        # These branch probabilities target the *paid pair* remaining resource,
        # not the full one-head baseline resource.
        baseline_q=sigmoid(intercept+slope*(limit-prefix-head))
        baseline=float(np.sum(prior*baseline_q))
        opportunity_loss=baseline-reference
        assert abs(selected-baseline-(paired_gain-opportunity_loss))<1e-12
        assert opportunity_loss>=-1e-12
        tails_a=rng.integers(0,available+1)
        tails_b=rng.integers(0,available+1)
        deployed_a=prefix+head[:,None]+head[None,:]+scorer_reserve+tails_a
        deployed_b=prefix+head[:,None]+head[None,:]+scorer_reserve+tails_b
        collection=prefix+head[:,None]+head[None,:]+scorer_reserve+tails_a+tails_b
        assert deployed_a.max()<=limit and deployed_b.max()<=limit
        rows.append(dict(case=case,baseline_success=baseline,
            barrier_reference_success=reference,selected_success=selected,
            paired_resource_conditioned_gain=paired_gain,
            resource_opportunity_loss=opportunity_loss,
            actual_same_budget_gain=selected-baseline,
            max_deployed_tokens=int(max(deployed_a.max(),deployed_b.max())),
            max_offline_collection_tokens=int(collection.max())))

    # Different head sizes leave a small common continuation budget. Even an
    # oracle ordering rule need not beat the single-head original-budget guide.
    prior=np.array([.5,.5]);pair=prior[:,None]*prior[None,:]
    head=np.array([2,35]);limit=80;prefix=10
    available=limit-prefix-head[:,None]-head[None,:]
    # Each action retains its own success law; construct a swap-consistent pair.
    qx=np.stack([np.clip(.1+available[0]*.015,0,.95),np.clip(.2+available[1]*.014,0,.95)])
    qy=qx.T
    delta=qy-qx
    accept=np.where(delta>0,1.,np.where(delta<0,0.,.5))
    selected=float(np.sum(pair*((1-accept)*qx+accept*qy)))
    reference=float(np.sum(pair*qx))
    baseline=float(prior@np.array([min(.95,.1+(limit-prefix-head[0])*.015),min(.95,.2+(limit-prefix-head[1])*.014)]))
    assert selected<baseline
    # A scheduler law concentrated on only one orientation is not exchangeable.
    # The old .5(Axy-Ayx) identity then returns half of the actual update gain.
    nonsymmetric_actual=.9-.1
    nonsymmetric_certificate=.5*(1-0)*(.9-.1)
    assert abs(nonsymmetric_actual-nonsymmetric_certificate)>.1
    report=dict(passed=True,finite_cases=len(rows),
        identity='For an exchangeable complete-head pair law and swap-consistent resource target, E[selected success]-E[reference X continuation at paid-pair resources]=.5 E[(Axy-Ayx)(QY-QX)]. Independence is sufficient but not necessary.',
        budget='P+cX+cY+O+chosen_tail <= L when b=L-P-cX-cY-O>=0 and chosen_tail<=b. Offline collection has two tails and may exceed L; that cost is separate, not erased.',
        opportunity='Relative to the same head-marginal one-head full-budget guide, gain=paired_gain - (V_one_head - V_paid_pair_reference). If original base has a different head law, its proposal-law difference is another term, not zero by assertion.',
        limits='All examples have complete heads within the declared quota. Missing heads/pairs must keep planned denominators and interval/failure reasons; do not condition them away. Actual deadline/continuation counters/provider requests belong in the target. Tokens are not billed USD. No fitted Qwen scorer or benchmark gain is claimed.',
        oracle_cost_counterexample=dict(baseline_success=baseline,barrier_reference_success=reference,oracle_selected_success=selected,net_gain=selected-baseline,head_costs=head.tolist()),
        nonexchangeable_counterexample=dict(actual_update_gain=nonsymmetric_actual,invalid_old_paired_certificate=nonsymmetric_certificate),rows=rows)
    Path('artifacts/cost_conditioned_pair_gain_math_20261011.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}))


if __name__=='__main__':verify()
