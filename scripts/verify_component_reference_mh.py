"""Finite protected-domain balance, oracle gain and cost tradeoff audit."""
import json
from pathlib import Path

import numpy as np


def main():
    rng=np.random.default_rng(2026101106)
    residual=0.;neutral=0.;dominance=0.;gain_identity=0.;negative_gain=0.;kernels=0
    cost_examples=[]
    for _ in range(128):
        p=rng.dirichlet(np.ones(8));m=rng.dirichlet(np.ones(8));value=rng.random(8)
        for weight in [.05,.25,.5,.75,.95]:
            for lam in [0.,.5,2.,4.]:
                h=1+np.expm1(lam)*value;z=np.dot(p,h);pi=p*h/z
                q=(1-weight)*p+weight*m
                marginal=np.zeros((8,8));component=np.zeros((8,8))
                # Last three responses are protected; raw q outside this
                # frozen domain contributes only a self-transition.
                for i in range(5):
                    for j in range(5):
                        if i==j:continue
                        marginal[i,j]=min(q[j],pi[j]*q[i]/pi[i])
                        component[i,j]=((1-weight)*min(p[j],pi[j]*p[i]/pi[i])
                            +weight*min(m[j],pi[j]*m[i]/pi[i]))
                for matrix in [marginal,component]:
                    np.fill_diagonal(matrix,1-matrix.sum(axis=1))
                flow=pi[:,None]*component
                residual=max(residual,float(np.max(np.abs(flow-flow.T))))
                if lam==0:neutral=max(neutral,float(np.max(np.abs(p@component-p))))
                off_diagonal=~np.eye(8,dtype=bool)
                dominance=max(dominance,float(np.max((component-marginal)[off_diagonal])))
                gain=float(np.dot(p@component-p,value))
                identity=z*sum(flow[i,j]*(value[j]-value[i])*(1/h[i]-1/h[j])
                    for i in range(8) for j in range(i+1,8))
                gain_identity=max(gain_identity,abs(gain-identity))
                negative_gain=max(negative_gain,-gain)
                if lam>0:
                    mg=float(np.dot(p@marginal-p,value))
                    # Illustrative scorer cost units, not measured wall time.
                    marginal_cost=1+2*3;component_cost=1+2*weight*3
                    cost_examples.append(dict(weight=weight,lam=lam,
                        marginal_gain=mg,component_gain=gain,
                        marginal_gain_per_cost=mg/marginal_cost,
                        component_gain_per_cost=gain/component_cost))
                kernels+=1
    assert max(residual,neutral,dominance,gain_identity,negative_gain)<1e-12
    out=dict(kernels=kernels,max_balance_residual=residual,max_neutral_residual=neutral,
        max_marginal_offdiagonal_dominance_violation=dominance,
        max_one_step_oracle_gain_identity_residual=gain_identity,
        max_oracle_gain_negative=negative_gain,
        illustrative_component_gain_per_cost_wins=sum(r['component_gain_per_cost']>r['marginal_gain_per_cost'] for r in cost_examples),
        illustrative_comparisons=len(cost_examples),
        measured_cost_claim=False,benchmark_gain_claim=False,
        claim='Both kernels preserve p0 H in the protected domain. Marginal-mixture MH '
            'dominates component-mixture MH per proposal. Component mixing needs '
            'cross-density scores only on the memory branch; cost-normalized advantage is conditional.',
        expected_cross_density_requests=dict(marginal=2,component='2*epsilon'),
        scope='Finite ideal probabilities and oracle Q. Numeric native scores, critic error '
            'and deadline effects remain outside this audit.')
    path=Path('/cpfs01/pnx/power_agent/artifacts/component_reference_mh_math_20261011.json')
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':main()
