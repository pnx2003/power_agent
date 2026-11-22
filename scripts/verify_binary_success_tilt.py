"""Finite exact check: a linear continuation-success tilt and noisy-Q limits."""
import json
from pathlib import Path

import numpy as np


def success_value(policy, transition, terminal):
    values = np.zeros((len(policy)+1, 2))
    values[-1] = terminal
    qs = np.zeros_like(policy)
    for t in range(len(policy)-1, -1, -1):
        qs[t] = np.sum(transition[t]*values[t+1][None,None,:],axis=-1)
        values[t] = np.sum(policy[t]*qs[t],axis=-1)
    return values, qs


def occupied_advantage(policy, reference, transition, qs):
    occupancy = np.array([1.,0.])
    total = 0.
    for t in range(len(policy)):
        advantages = np.sum((policy[t]-reference[t])*qs[t],axis=-1)
        total += float(occupancy@advantages)
        occupancy = np.sum(occupancy[:,None,None]*policy[t,:,:,None]*transition[t],axis=(0,1))
    return total


def tilt(reference, estimate, c):
    weights=reference*(1+c*estimate)
    return weights/weights.sum(axis=-1,keepdims=True)


def main():
    rng=np.random.default_rng(2026101115)
    rows=[]
    c=np.expm1(3.)
    for case in range(256):
        reference=rng.uniform(.05,1.,(4,2,2));reference/=reference.sum(axis=-1,keepdims=True)
        transition=rng.uniform(.02,1.,(4,2,2,2));transition/=transition.sum(axis=-1,keepdims=True)
        value,q=success_value(reference,transition,np.array([0.,1.]))
        exact=tilt(reference,q,c);exact_value,_=success_value(exact,transition,np.array([0.,1.]))
        variance=np.sum(reference*(q-value[:-1,:,None])**2,axis=-1)
        predicted=c*variance/(1+c*value[:-1])
        actual=np.sum((exact-reference)*q,axis=-1)
        for delta in [.02,.1,.3]:
            estimate=np.clip(q+rng.uniform(-delta,delta,q.shape),0.,1.)
            proposal=tilt(reference,estimate,c)
            mean=np.sum(reference*estimate,axis=-1)
            variance_hat=np.sum(reference*(estimate-mean[:,:,None])**2,axis=-1)
            mad=np.sum(reference*abs(estimate-mean[:,:,None]),axis=-1)
            lower=c*(variance_hat-delta*mad)/(1+c*mean)
            advantage=np.sum((proposal-reference)*q,axis=-1)
            covariance=np.sum(reference*(q-value[:-1,:,None])*(estimate-mean[:,:,None]),axis=-1)
            covariance_formula=c*covariance/(1+c*mean)
            safe=np.where((lower>=0)[:,:,None],proposal,reference)
            safe_value,_=success_value(safe,transition,np.array([0.,1.]))
            noisy_value,_=success_value(proposal,transition,np.array([0.,1.]))
            rows.append(dict(case=case,assumed_certified_uniform_error=delta,
                exact_gain=float(exact_value[0,0]-value[0,0]),
                variance_advantage_error=float(np.max(abs(actual-predicted))),
                noisy_gain=float(noisy_value[0,0]-value[0,0]),
                safe_gain=float(safe_value[0,0]-value[0,0]),
                safe_states=int(np.sum(lower>=0)),
                covariance_identity_error=float(np.max(abs(advantage-covariance_formula))),
                lower_bound_violation=float(np.max(lower-advantage)),
                performance_difference_error=abs(float(noisy_value[0,0]-value[0,0])-occupied_advantage(proposal,reference,transition,q))))
    passed=all(r['exact_gain']>=-1e-12 and r['safe_gain']>=-1e-12
        and r['variance_advantage_error']<1e-12 and r['covariance_identity_error']<1e-12
        and r['performance_difference_error']<1e-12 and r['lower_bound_violation']<1e-12 for r in rows)
    summary={str(d):dict(cases=256,noisy_losses=sum(r['noisy_gain']<0 for r in rows if r['assumed_certified_uniform_error']==d),
        safe_losses=sum(r['safe_gain']<-1e-12 for r in rows if r['assumed_certified_uniform_error']==d),
        certified_states=sum(r['safe_states'] for r in rows if r['assumed_certified_uniform_error']==d)) for d in [.02,.1,.3]}
    out=dict(passed=bool(passed),rows=rows,summary=summary,
        theorem='For terminal binary R and exact Q0, pi_new proportional pi0*(1+c*Q0) improves success under fixed dynamics. Advantage=c*Var_pi0(Q0)/(1+c*V0). For estimated Qhat it is c*Cov_pi0(Q0,Qhat)/(1+c*E_pi0 Qhat). A certified pointwise error delta implies advantage>=c*(Var(Qhat)-delta*MAD(Qhat))/(1+c*mean(Qhat)); fall back to pi0 unless this lower bound is nonnegative.',
        limitation='Known finite policies/transitions and true uniform-error certificates only. No certificate for deployed critics, no estimator of Qwen Q0, no charged online testing cost, and no benchmark gain claim. Binary-only refinement does not refute continuous-payoff risk counterexample.')
    Path('artifacts/binary_success_tilt_math_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='rows'}))
    assert passed


if __name__=='__main__':
    main()
