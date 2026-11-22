"""Exact finite-law audits for the protected-domain action kernel and neutral arm."""
import json
import math
from pathlib import Path

import numpy as np
from power_agent.action_boundary_value_mh import acceptance_log_ratio

ROOT=Path(__file__).resolve().parents[1]


def kernel(q,value,domain,lam):
    out=np.eye(len(q))
    for x in domain:
        for y in domain:
            if x==y:continue
            out[x,y]=q[y]*min(1.,math.exp(acceptance_log_ratio(value[x],value[y],lam)))
            out[x,x]-=out[x,y]
    return out


def main():
    rng=np.random.default_rng(202610112)
    maximum_balance=maximum_gain_error=maximum_neutral_error=maximum_protected_error=0.
    minimum_surrogate_gain=math.inf
    examples=[]
    for index in range(128):
        q=rng.dirichlet(np.ones(8));value=rng.uniform(0,1,8)
        reward=rng.integers(0,2,8);reward[0]=0;reward[1]=1
        domain=np.arange(4);protected=np.arange(4,8)
        neutral=q@kernel(q,value,domain,0.)
        maximum_neutral_error=max(maximum_neutral_error,float(np.abs(neutral-q).max()))
        mass=float(q[domain].sum())
        success=[i for i in domain if reward[i]==1]
        failure=[i for i in domain if reward[i]==0]
        p=float(q[success].sum()/mass)
        for lam in (.5,1.,2.,4.):
            k=kernel(q,value,domain,lam);selected=q@k
            target=q*np.exp(lam*value);target/=target.sum()
            flow=target[:,None]*k
            balance=float(np.abs(flow-flow.T).max())
            maximum_balance=max(maximum_balance,balance)
            maximum_protected_error=max(maximum_protected_error,
                float(np.abs(selected[protected]-q[protected]).max()))
            gain=float(selected@reward-q@reward)
            ranking=sum(q[s]/(mass*p)*q[f]/(mass*(1-p))*
                np.sign(value[s]-value[f])*(-math.expm1(-lam*abs(value[s]-value[f])))
                for s in success for f in failure)
            identity=mass**2*p*(1-p)*ranking
            maximum_gain_error=max(maximum_gain_error,abs(gain-identity))
            kl=lambda a,b:float(np.sum(a*np.log(a/b)))
            surrogate_gain=kl(q,target)-kl(selected,target)
            direct=lam*float(selected@value-q@value)-kl(selected,q)
            assert abs(surrogate_gain-direct)<1e-12
            minimum_surrogate_gain=min(minimum_surrogate_gain,surrogate_gain)
            if index<2:
                examples.append(dict(lambda_reward=lam,eligible_mass=mass,
                    base_success=float(q@reward),selected_success=float(selected@reward),
                    true_reward_gain=gain,weighted_rank_score=float(ranking),
                    regularized_surrogate_gain=surrogate_gain,
                    original_mass_on_protected_states=float(q[protected].sum()),
                    selected_mass_on_protected_states=float(selected[protected].sum())))
    assert maximum_balance<1e-12
    assert maximum_gain_error<1e-12
    assert maximum_neutral_error<1e-12
    assert maximum_protected_error<1e-12
    assert minimum_surrogate_gain>=-1e-12
    output=dict(distributions=128,lambda_values=[.5,1,2,4],conditional_kernels=512,
        maximum_detailed_balance_error=maximum_balance,
        maximum_binary_reward_identity_error=maximum_gain_error,
        maximum_neutral_control_distribution_error=maximum_neutral_error,
        maximum_protected_mass_error=maximum_protected_error,
        minimum_regularized_surrogate_gain=minimum_surrogate_gain,examples=examples,
        assumptions='Fixed public history/resources/domain; equal T1 probability '
          'of each eligible complete response under both reply caps; no asymmetric '
          'latency censorship; fixed scalar value. Protected domain is not irreducible.',
        true_reward_guarantee='Only when weighted conditional success/failure ranking is positive. '
          'Sampling and critic computation costs require separate net-value evidence.',
        global_exact_sample_claim=False,benchmark_improvement_claim=False)
    path=ROOT/'artifacts/action_boundary_mh_math_20261011.json'
    path.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k not in ('examples','assumptions','true_reward_guarantee')}))


if __name__=='__main__':main()
