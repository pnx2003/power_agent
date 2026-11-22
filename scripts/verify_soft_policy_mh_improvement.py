"""Finite MH realizes a KL-regularized policy-improvement step without actor RL.

The target is p0 exp(lambda Q0), not the free-trajectory binary reward MGF.
Stationarity and data processing give the local utility inequality; stochastic
environment transitions remain fixed for the finite-horizon policy theorem.
"""
import json
from pathlib import Path
import numpy as np


def kl(p,q):return float(np.sum(p*np.log(p/q)))


def kernel(base,memory,value,lam):
    h=np.exp(lam*value);k=np.eye(6)
    for group in [np.array([0,1,2]),np.array([3,4,5])]:
        p=base[group]/base[group].sum();m=memory[group]/memory[group].sum()
        for i,x in enumerate(group[:2]):
            for j,y in enumerate(group[:2]):
                if x==y:continue
                ratio=h[y]/h[x]
                flow=.5*p[j]*min(1.,ratio)+.5*m[j]*min(1.,ratio*base[y]*m[i]/(base[x]*m[j]))
                k[x,y]=flow;k[x,x]-=flow
    return k


def evaluate(policy,prior,transition,terminal,tau):
    steps,states,_=policy.shape;value=np.zeros((steps+1,states));value[-1]=terminal
    for t in range(steps-1,-1,-1):
        q=np.einsum('sak,k->sa',transition[t],value[t+1])
        penalty=np.sum(policy[t]*np.log(policy[t]/prior[t]),axis=1)
        value[t]=np.sum(policy[t]*q,axis=1)-tau*penalty
    return value


def main():
    rng=np.random.default_rng(2026101109);mdps=128;steps=4;states=5;actions=6;delta=.05
    balance=identity=contraction=approx_bound=global_bound=0.
    minimum_local_utility=minimum_global_soft_gain=minimum_global_reward_gain=1.
    transitions=0
    for _ in range(mdps):
        dynamics=rng.dirichlet(np.ones(states),size=(steps,states,actions))
        base=rng.dirichlet(np.ones(actions),size=(steps,states))
        memory=rng.dirichlet(np.ones(actions),size=(steps,states))
        terminal=rng.integers(0,2,states)
        original=evaluate(base,base,dynamics,terminal,0.)
        q0=np.stack([np.einsum('sak,k->sa',dynamics[t],original[t+1]) for t in range(steps)])
        error=rng.uniform(-delta,delta,size=q0.shape);qhat=np.clip(q0+error,0,1)
        for lam in [.5,2.,4.,16.]:
            tau=1/lam;improved=np.zeros_like(base);approx=np.zeros_like(base)
            for t in range(steps):
                for s in range(states):
                    p=base[t,s];q=q0[t,s];h=np.exp(lam*q);target=p*h/(p@h)
                    k=kernel(p,memory[t,s],q,lam);flow=target[:,None]*k
                    balance=max(balance,float(abs(flow-flow.T).max()))
                    mu=p.copy();previous=kl(mu,target)
                    for iteration in range(8):
                        mu=mu@k;distance=kl(mu,target)
                        contraction=max(contraction,distance-previous);previous=distance
                        gain=float(mu@q-tau*kl(mu,p)-p@q)
                        minimum_local_utility=min(minimum_local_utility,gain)
                        exact=tau*(kl(p,target)-distance)
                        identity=max(identity,abs(gain-exact));transitions+=1
                        if iteration==0:improved[t,s]=mu
                    approx[t,s]=p@kernel(p,memory[t,s],qhat[t,s],lam)
                    local=float(approx[t,s]@q-tau*kl(approx[t,s],p)-p@q)
                    approx_bound=max(approx_bound,-2*delta-local)
            soft=evaluate(improved,base,dynamics,terminal,tau)
            reward=evaluate(improved,base,dynamics,terminal,0.)
            inaccurate=evaluate(approx,base,dynamics,terminal,tau)
            minimum_global_soft_gain=min(minimum_global_soft_gain,float((soft-original).min()))
            minimum_global_reward_gain=min(minimum_global_reward_gain,float((reward-original).min()))
            for t in range(steps):global_bound=max(global_bound,float((original[t]-inaccurate[t]-2*(steps-t)*delta).max()))
    assert max(balance,identity,contraction,approx_bound,global_bound)<1e-11
    assert min(minimum_local_utility,minimum_global_soft_gain,minimum_global_reward_gain)>-1e-11
    q=np.array([.1,.2]);p=np.array([.5,.5]);lam=16.
    gibbs=p*np.exp(lam*q);gibbs/=gibbs.sum()
    mgf=p*(1+np.expm1(lam)*q);mgf/=mgf.sum()
    out=dict(stochastic_mdps=mdps,audited_transitions=transitions,
        max_balance_residual=balance,max_variational_identity_residual=identity,
        max_kl_contraction_violation=contraction,
        minimum_local_regularized_advantage=minimum_local_utility,
        minimum_finite_horizon_regularized_value_gain=minimum_global_soft_gain,
        minimum_finite_horizon_reward_gain=minimum_global_reward_gain,
        approximate_uniform_q_error=delta,max_local_error_bound_violation=approx_bound,
        max_global_error_bound_violation=global_bound,
        target='pi_star(a|s)=p0(a|s)*exp(lambda*Q0(s,a))/Z(s)',
        variational_identity='E_mu Q0 - KL(mu||p0)/lambda - E_p0 Q0 = [KL(p0||pi_star)-KL(mu||pi_star)]/lambda >= 0; mu=p0 K^m, pi_star K=pi_star',
        causal_claim='At every state, exact stationarity gives local KL-regularized improvement; '
            'finite-horizon induction under unchanged stochastic environment dynamics gives '
            'V_new_regularized>=V_base and hence V_new_reward>=V_base.',
        approximation_claim='Uniform Q error delta permits local regularized loss at most 2delta and horizon loss at most 2Tdelta.',
        objective_distinction=dict(binary_predictive_success=q.tolist(),lambda_value=lam,
            causal_one_step_gibbs_policy=gibbs.tolist(),free_binary_mgf_action_marginal=mgf.tolist(),
            limit='As lambda grows, the MGF action marginal approaches normalized p0*Q0; Gibbs improvement concentrates on maximizers of Q0. These optimize different objectives.'),
        limits='Oracle or uniformly accurate Q0 is required. This is one soft-policy-improvement step, '
            'not generally the fully optimized RL policy. Actual MH time and token cost must '
            'be included in the resource state or assessed separately. Finite protected-domain '
            'kernels need not mix globally. Deployed deadlines and numerical scores are approximations.',
        benchmark_gain_claim=False)
    path=Path('/cpfs01/pnx/power_agent/artifacts/soft_policy_mh_improvement_math_20261011.json')
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':main()
