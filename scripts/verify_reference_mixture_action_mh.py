"""Protected mixture-proposal balance, finite reward gain, and minorization."""
import json
import math
from pathlib import Path
import numpy as np

from power_agent.base_reference_action_mh import reference_acceptance_ratio

ROOT=Path(__file__).resolve().parents[1]


def main():
    rng=np.random.default_rng(202610115)
    balance=neutral=gain_error=protected=minorization_error=0.
    count=0;minimum_aligned_gain=1.;minimum_domain_delta=1.
    for _ in range(128):
        p=rng.dirichlet(np.ones(8));memory=rng.dirichlet(np.ones(8))
        reward=rng.integers(0,2,8);value=rng.uniform(0,1,8)
        domain=np.arange(5)
        for weight in (.05,.25,.5,.75,.95):
            q=(1-weight)*p+weight*memory
            for lam,transform in ((l,f) for l in (0.,.5,2.,4.) for f in ('exponential_mean','binary_success_mgf')):
                potential=lambda v:lam*v if transform=='exponential_mean' else np.log1p(np.expm1(lam)*v)
                def kernel(v):
                    scores=potential(v)
                    k=np.eye(8)
                    for x in domain:
                        for y in domain:
                            if x==y:continue
                            ratio=reference_acceptance_ratio(math.log(p[x]),math.log(p[y]),
                                math.log(memory[x]),math.log(memory[y]),scores[x],scores[y],1.,weight)
                            k[x,y]=q[y]*math.exp(min(0.,ratio));k[x,x]-=k[x,y]
                    return k
                k=kernel(value);potentials=potential(value);target=p*np.exp(potentials);target/=target.sum()
                flow=target[:,None]*k
                balance=max(balance,float(np.abs(flow-flow.T).max()))
                selected=p@k
                protected=max(protected,float(np.abs(selected[5:]-p[5:]).max()))
                if lam==0:neutral=max(neutral,float(np.abs(selected-p).max()))
                exact_gain=0.
                for failure in domain[reward[domain]==0]:
                    for success in domain[reward[domain]==1]:
                        t=potentials[success]-potentials[failure]
                        a=p[failure]*q[success];b=p[success]*q[failure]
                        exact_gain+=min(a,b*math.exp(t))-min(b,a*math.exp(-t))
                gain_error=max(gain_error,abs(float(selected@reward-p@reward)-exact_gain))
                zd=float(np.sum(p[domain]*np.exp(potentials[domain])))
                domain_target=p[domain]*np.exp(potentials[domain])/zd
                delta=(1-weight)*zd/math.exp(lam)
                violation=float(np.maximum(delta*domain_target[None,:]-k[np.ix_(domain,domain)],0).max())
                minorization_error=max(minorization_error,violation)
                minimum_domain_delta=min(minimum_domain_delta,delta)
                aligned=float((p@kernel(reward))@reward-p@reward)
                if lam>0:minimum_aligned_gain=min(minimum_aligned_gain,aligned)
                count+=1
    assert max(balance,neutral,gain_error,protected,minorization_error)<1e-12
    assert minimum_aligned_gain>=-1e-12
    out=dict(kernels=count,maximum_balance_error=balance,maximum_neutral_error=neutral,
        maximum_binary_reward_gain_identity_error=gain_error,
        maximum_protected_mass_error=protected,maximum_domain_minorization_violation=minorization_error,
        minimum_aligned_reward_gain=minimum_aligned_gain,
        minimum_tested_domain_minorization=minimum_domain_delta,
        proposal='q=(1-epsilon)*p0+epsilon*p_memory; epsilon in (0,1)',
        target='p0*exp(potential) with a protected complement; potential=lambda*v or log(1+(exp(lambda)-1)*v)',
        potential_transforms=['exponential_mean','binary_success_mgf'],
        finite_gain_identity='Sum over success/failure pairs in D of min(pF*qS,pS*qF*exp(t))-min(pS*qF,pF*qS*exp(-t)); t=potentialS-potentialF',
        domain_minorization='K_D(x,y)>=delta*pi_D(y); delta=(1-epsilon)*Z_D*exp(-lambda), Z_D=sum_D p0*exp(potential)',
        mixing_bound='Conditional on starting in D, TV after k uncensored steps <= (1-delta)^k. Protected outside mass prevents a global convergence claim.',
        mixture_component_note='This implementation uses marginal-mixture MH. A separate valid design draws a state-independent component and applies its own fully corrected MH kernel; that random mixture also preserves the target.',
        scope='Exact fixed finite distributions. Native numerical variability, time censorship, future-value error and added compute limit deployed claims.',
        benchmark_gain_claim=False)
    path=ROOT/'artifacts/reference_mixture_action_mh_math_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':main()
