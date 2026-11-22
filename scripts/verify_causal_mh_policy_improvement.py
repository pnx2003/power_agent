"""Finite stochastic environments: oracle-Q MH policy improvement without RL."""
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def protected_kernel(base,memory,q_value,lam):
    # Two reasoning prefixes, three command choices each; the last command
    # in each group is protected. Prefix mass is preserved.
    weights=1+np.expm1(lam)*q_value; k=np.eye(6)
    for group in (np.array([0,1,2]),np.array([3,4,5])):
        conditional=base[group]/base[group].sum()
        proposal=.5*conditional+.5*memory[group]/memory[group].sum()
        for i,x in enumerate(group[:2]):
            for j,y in enumerate(group[:2]):
                if x==y:continue
                ratio=(base[y]*weights[y]*proposal[i])/(base[x]*weights[x]*proposal[j])
                k[x,y]=proposal[j]*min(1.,ratio);k[x,x]-=k[x,y]
    return k


def evaluate(policy,transition,terminal_reward):
    steps,states,_=policy.shape
    value=np.zeros((steps+1,states));value[-1]=terminal_reward
    q=np.zeros_like(policy)
    for t in range(steps-1,-1,-1):
        q[t]=np.einsum('sak,k->sa',transition[t],value[t+1])
        value[t]=np.sum(policy[t]*q[t],axis=1)
    return value,q


def main():
    rng=np.random.default_rng(202610116);steps=5;states=6;actions=6;delta=.05
    minimum_oracle_advantage=minimum_oracle_value_gain=minimum_approximate_value_gain=1.
    maximum_identity_error=maximum_bound_violation=0.
    for _ in range(128):
        transition=rng.dirichlet(np.ones(states),size=(steps,states,actions))
        base=rng.dirichlet(np.ones(actions),size=(steps,states))
        memory=rng.dirichlet(np.ones(actions),size=(steps,states))
        terminal=rng.integers(0,2,states)
        v0,q0=evaluate(base,transition,terminal)
        improved=np.zeros_like(base);approx=np.zeros_like(base)
        error=rng.uniform(-delta,delta,size=q0.shape)
        qhat=np.clip(q0+error,0,1)
        for t in range(steps):
            for s in range(states):
                k=protected_kernel(base[t,s],memory[t,s],q0[t,s],4.)
                improved[t,s]=base[t,s]@k
                advantage=float(improved[t,s]@q0[t,s]-v0[t,s])
                minimum_oracle_advantage=min(minimum_oracle_advantage,advantage)
                h=1+math.expm1(4.)*q0[t,s];z=float(base[t,s]@h)
                target=base[t,s]*h/z;flow=target[:,None]*k
                identity=0.
                for i in range(actions):
                    for j in range(i+1,actions):
                        identity+=z*flow[i,j]*(q0[t,s,j]-q0[t,s,i])*(1/h[i]-1/h[j])
                maximum_identity_error=max(maximum_identity_error,abs(identity-advantage))
                approx[t,s]=base[t,s]@protected_kernel(base[t,s],memory[t,s],qhat[t,s],4.)
        v1,_=evaluate(improved,transition,terminal);va,_=evaluate(approx,transition,terminal)
        minimum_oracle_value_gain=min(minimum_oracle_value_gain,float(np.min(v1-v0)))
        minimum_approximate_value_gain=min(minimum_approximate_value_gain,float(np.min(va-v0)))
        for t in range(steps):
            maximum_bound_violation=max(maximum_bound_violation,float(np.maximum(v0[t]-va[t]-2*(steps-t)*delta,0).max()))
    assert minimum_oracle_advantage>=-1e-12 and minimum_oracle_value_gain>=-1e-12
    assert maximum_identity_error<1e-12 and maximum_bound_violation<1e-12
    p=np.array([.5,.5]);true_q=np.array([.1,.9]);wrong_q=np.array([.9,.1])
    h=1+math.expm1(4.)*wrong_q
    k=np.array([[1.,0.],[0.,1.]])
    k[0,1]=.5*min(1.,h[1]/h[0]);k[0,0]-=k[0,1]
    k[1,0]=.5*min(1.,h[0]/h[1]);k[1,1]-=k[1,0]
    misleading=float((p@k)@true_q);assert misleading<float(p@true_q)
    out=dict(stochastic_mdps=128,horizon=steps,states=states,response_actions=actions,
        retained_reasoning_groups=2,protected_actions=2,
        minimum_oracle_one_step_advantage=minimum_oracle_advantage,
        minimum_oracle_causal_policy_value_gain=minimum_oracle_value_gain,
        maximum_pair_flow_identity_error=maximum_identity_error,
        approximate_q_uniform_error=delta,minimum_approximate_value_gain=minimum_approximate_value_gain,
        maximum_approximation_bound_violation=maximum_bound_violation,
        identity='E_(p0 K) Q0 - E_p0 Q0 = Z*sum_i<j Fij*(Q0j-Q0i)*(1/Hi-1/Hj) >= 0; H=1+(exp(lambda)-1)*Q0, Fij=pi_i*Kij',
        causal_policy_theorem='If this holds at every state and time for the true original-policy future Q0, finite-horizon policy improvement gives V_new>=V_original under the SAME stochastic environment transition law.',
        approximate_q_bound='Uniform |Qhat-Q0|<=delta implies local advantage>=-2delta and V_new(t)>=V0(t)-2*(T-t)*delta.',
        misleading_critic_counterexample=dict(original_value=float(p@true_q),mh_value=misleading),
        limits='Oracle or uniformly calibrated base-continuation Q is required. Extra search resource consumption must be included in the augmented state or accounted for separately. The deployed zero-shot critic has no verified uniform error bound. No benchmark improvement claim.',
        benchmark_gain_claim=False)
    (ROOT/'artifacts/causal_mh_policy_improvement_math_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))


if __name__=='__main__':main()
