"""Finite projection-risk identity and command-only critic counterexample."""
import json
from pathlib import Path
import numpy as np


def main():
    rng=np.random.default_rng(2026101108);residual=0.;ordering=0.;uniform=0.
    for _ in range(512):
        p=rng.dirichlet(np.ones(12));q=rng.random(12)
        coarse=np.repeat(np.arange(3),4);fine=np.repeat(np.arange(6),2)
        def projection(groups):
            return np.array([np.dot(p[groups==g],q[groups==g])/p[groups==g].sum() for g in groups])
        qc=projection(coarse);qf=projection(fine)
        coarse_risk=float(p@((q-qc)**2));fine_risk=float(p@((q-qf)**2))
        improvement=float(p@((qf-qc)**2))
        residual=max(residual,abs(coarse_risk-fine_risk-improvement))
        ordering=max(ordering,fine_risk-coarse_risk)
        lower=max((q[coarse==g].max()-q[coarse==g].min())/2 for g in range(3))
        uniform=max(uniform,lower-float(abs(q-qc).max()))
    p=np.array([.5,.5]);q=np.array([.1,.9]);coarse_q=np.array([.5,.5])
    def selected(values):
        h=1+np.expm1(4.)*values;k=np.eye(2)
        for i,j in [(0,1),(1,0)]:k[i,j]=p[j]*min(1.,h[j]/h[i]);k[i,i]-=k[i,j]
        return float((p@k)@q)
    assert max(residual,ordering,uniform)<1e-12
    out=dict(distributions=512,max_projection_identity_residual=residual,
        max_fine_risk_ordering_violation=ordering,max_uniform_lower_bound_violation=uniform,
        projection_identity='E[(Q-Qcoarse)^2]-E[(Q-Qfine)^2]=E[(Qfine-Qcoarse)^2]>=0 for nested features and Bayes conditional means.',
        indistinguishability_bound='For two full responses mapped to the same critic input, every critic has max absolute Q error at least half their true-Q gap.',
        same_commands_different_future_context_counterexample=dict(base_success=float(p@q),
            command_only_mh_success=selected(coarse_q),full_context_oracle_mh_success=selected(q),
            irreducible_coarse_q_squared_error=float(p@((q-coarse_q)**2)),
            minimum_uniform_error=.4),
        limits='Actual LM scores need not be Bayes-optimal. More context can worsen deployed scores. '
            'The counterexample proves a missing-information possibility, not that every real failure has this cause. '
            'Critic compute, resource state and stochastic environment effects remain to be measured.',
        benchmark_gain_claim=False)
    path=Path('/cpfs01/pnx/power_agent/artifacts/critic_information_math_20261011.json')
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':main()
