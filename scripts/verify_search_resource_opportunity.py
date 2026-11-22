"""Resource-aware one-update reward identity, including candidate-dependent cost."""
import json

import numpy as np

from scripts.run_research_expanded_boundary import ROOT


def transition(p, q, values, scale):
    flow = p[:,None]*q[None,:]
    density = flow.T/flow
    preference = scale*(values[None,:]-values[:,None])
    return np.minimum(1.,np.exp(preference))*np.minimum(1.,density)


def audit(p, q, curve, costs, scale):
    budget = curve.shape[0]-1
    values = curve[-1]
    alpha = transition(p,q,values,scale)
    w = p[:,None]*q[None,:]
    x,y = np.indices(w.shape)
    reduced = curve[budget-costs]
    qx = reduced[x,y,x]
    qy = reduced[x,y,y]
    baseline = float(p@values)
    ideal_gain = float(np.sum(w*alpha*(values[None,:]-values[:,None])))
    loss = float(np.sum(w*(alpha*(values[None,:]-qy)+(1-alpha)*(values[:,None]-qx))))
    actual = float(np.sum(w*(alpha*qy+(1-alpha)*qx)))-baseline
    lipschitz = float(np.max(np.diff(curve,axis=0)))
    expected_cost = float(np.sum(w*costs))
    return dict(baseline=baseline,ideal_gain=ideal_gain,resource_loss=loss,
        actual_gain=actual,identity_error=abs(actual-(ideal_gain-loss)),
        expected_cost=expected_cost,lipschitz=lipschitz,
        lower_bound=ideal_gain-lipschitz*expected_cost)


def main():
    rng = np.random.default_rng(2026101114)
    rows = []
    for _ in range(1024):
        n = int(rng.integers(2,10)); budget=15
        p = rng.dirichlet(np.ones(n));q=rng.dirichlet(np.ones(n))
        cumulative=np.cumsum(rng.uniform(0,.1,size=(budget+1,n)),axis=0)
        curve=cumulative/cumulative[-1]*rng.uniform(.05,1.,size=n)
        maximum_cost=int(rng.integers(0,6))
        costs=rng.integers(0,maximum_cost+1,size=(n,n))
        r=audit(p,q,curve,costs,float(rng.uniform(.1,8)))
        assert r['identity_error']<1e-12
        assert r['ideal_gain']>=-1e-12 and r['resource_loss']>=-1e-12
        assert r['actual_gain']>=r['lower_bound']-1e-12
        rows.append(r)
    # A correct full-budget preference can consume the time needed by the
    # preferred action. The underlying task environment itself stays fixed.
    curve=np.zeros((11,2));curve[:,0]=.5;curve[9:,1]=1.
    counterexample=audit(np.array([.4,.6]),np.array([.4,.6]),curve,np.full((2,2),3),4.)
    assert counterexample['ideal_gain']>0 and counterexample['actual_gain']<0
    path=ROOT/'artifacts/search_resource_opportunity_math_20261011.json'
    out=dict(passed=True,distributions=len(rows),
        maximum_identity_error=max(r['identity_error'] for r in rows),
        minimum_bound_slack=min(r['actual_gain']-r['lower_bound'] for r in rows),
        oracle_updates_with_negative_resource_adjusted_gain=sum(r['actual_gain']<0 for r in rows),
        counterexample=counterexample,
        assumptions='Finite actions, full-budget reciprocal oracle-value kernel, fixed environment during search, '
            'nonnegative candidate-dependent integer cost, monotone resource value curves. '
            'The bound uses a known uniform resource Lipschitz constant. Actual agent curves and constants are unknown.',
        benchmark_success_claim=False)
    path.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))


if __name__=='__main__':
    main()
