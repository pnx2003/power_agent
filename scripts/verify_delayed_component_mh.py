"""Finite balance, oracle gain and exact expected score-call accounting."""
import json
from pathlib import Path
import numpy as np


def main():
    rng = np.random.default_rng(2026101107)
    balance = neutral = dominance = identity_error = negative_gain = 0.
    kernels = 0
    calls = []
    for _ in range(128):
        p = rng.dirichlet(np.ones(8)); m = rng.dirichlet(np.ones(8)); v = rng.random(8)
        for epsilon in [.05,.25,.5,.75,.95]:
            for lam in [0.,.5,2.,4.]:
                h = 1+np.expm1(lam)*v; z = p@h; pi = p*h/z
                regular = np.zeros((8,8)); delayed = np.zeros((8,8)); call_count = 0.
                for i in range(5):
                    for j in range(5):
                        a = h[j]/h[i]; b = p[j]*m[i]/(p[i]*m[j])
                        # Density calls happen also when i == j. The full
                        # proposal generation/critic cost is excluded here.
                        call_count += 2*epsilon*p[i]*m[j]*min(1.,a)
                        if i == j:continue
                        regular[i,j] = (1-epsilon)*p[j]*min(1.,a)+epsilon*m[j]*min(1.,a*b)
                        delayed[i,j] = (1-epsilon)*p[j]*min(1.,a)+epsilon*m[j]*min(1.,a)*min(1.,b)
                for matrix in [regular,delayed]:np.fill_diagonal(matrix,1-matrix.sum(axis=1))
                flow = pi[:,None]*delayed
                balance = max(balance,float(np.abs(flow-flow.T).max()))
                if lam == 0:neutral = max(neutral,float(np.abs(p@delayed-p).max()))
                off = ~np.eye(8,dtype=bool)
                dominance = max(dominance,float((delayed-regular)[off].max()))
                gain = float((p@delayed-p)@v)
                identity = z*sum(flow[i,j]*(v[j]-v[i])*(1/h[i]-1/h[j]) for i in range(8) for j in range(i+1,8))
                identity_error = max(identity_error,abs(gain-identity));negative_gain = max(negative_gain,-gain)
                ordinary_calls = 2*epsilon*p[:5].sum()*m[:5].sum()
                assert call_count <= ordinary_calls+1e-12
                calls.append(dict(lam=lam,regular=ordinary_calls,delayed=call_count))
                kernels += 1
    assert max(balance,neutral,dominance,identity_error,negative_gain)<1e-12
    out = dict(kernels=kernels,max_balance_residual=balance,max_neutral_residual=neutral,
        max_regular_offdiagonal_dominance_violation=dominance,
        max_oracle_gain_identity_residual=identity_error,max_negative_oracle_gain=negative_gain,
        expected_cross_score_ratio=sum(r['delayed'] for r in calls)/sum(r['regular'] for r in calls),
        synthetic_probabilities=True,measured_cost_claim=False,benchmark_gain_claim=False,
        formula='memory acceptance=min(1,H_y/H_x)*min(1,p0_y*pm_x/(p0_x*pm_y)); original acceptance=min(1,H_y/H_x)',
        claim='Two reciprocal factors preserve p0 H. Cross scores follow the first acceptance only. '
              'Regular component MH dominates per proposal; fewer scores alone do not imply better gain per cost.',
        limits='Oracle-Q gain identity excludes search resource consumption. Actual critic errors, numerical '
               'scores, invalid-domain proposals and deadlines require live measurement.')
    path = Path('/cpfs01/pnx/power_agent/artifacts/delayed_component_mh_math_20261011.json')
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__ == '__main__':main()
