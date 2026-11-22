"""Executable finite-state checks; proofs and assumptions accompany the report."""

import itertools
import json
import math
from pathlib import Path


def normalize(values):
    total=sum(values)
    return [v/total for v in values]


def sigmoid(x):
    return 1/(1+math.exp(-x))


def logit(p):
    return math.log(p/(1-p))


def pass_k(s,k):
    return 1-(1-s)**k


def reward_tilt(prior,reward,beta):
    return normalize([p*math.exp(beta*r) for p,r in zip(prior,reward)])


STATES=list(itertools.product((0,1),repeat=2))


def suffix_probability(distribution,state,cut):
    denominator=sum(p for s,p in zip(STATES,distribution) if s[:cut]==state[:cut])
    return distribution[STATES.index(state)]/denominator


def kernel(target,proposal):
    # State-dependent cuts test the reverse term, not just independence MH.
    laws=[[.25,.75] if s[-1]==0 else [.6,.4] for s in STATES]
    matrix=[[0.]*4 for _ in STATES]
    for i,x in enumerate(STATES):
        for cut in (0,1):
            for j,y in enumerate(STATES):
                if x[:cut]!=y[:cut]:continue
                qy=suffix_probability(proposal,y,cut)
                qx=suffix_probability(proposal,x,cut)
                acceptance=min(1,target[j]*qx*laws[j][cut]/(target[i]*qy*laws[i][cut]))
                matrix[i][j]+=laws[i][cut]*qy*acceptance
                matrix[i][i]+=laws[i][cut]*qy*(1-acceptance)
    balance=max(abs(target[i]*matrix[i][j]-target[j]*matrix[j][i]) for i in range(4) for j in range(4))
    stationary=max(abs(sum(target[i]*matrix[i][j] for i in range(4))-target[j]) for j in range(4))
    assert balance<1e-14 and stationary<1e-14
    assert all(abs(sum(row)-1)<1e-14 for row in matrix)
    return dict(detailed_balance_error=balance,stationarity_error=stationary,matrix=matrix)


def verify():
    base=[.8,.2];powered=normalize([p*p for p in base])
    s=.2;k=4;b=pass_k(s,k)
    beta=logit(b)-logit(s)
    ideal=reward_tilt(base,[0,1],beta)
    assert abs(ideal[1]-b)<1e-14
    counterexample=dict(base_success=s,power2_success=powered[1],base_pass4=b,
        ideal_reward_beta_matching_pass4=beta,ideal_reward_success=ideal[1],
        power2_reward_beta_matching_pass4=logit(b)-logit(powered[1]))
    p=[.56,.14,.06,.24];pd=[.24,.06,.595,.105]
    pi=normalize([v*v for v in p]);pid=normalize([v*v for v in pd]);correct=2
    old=kernel(pi,p);proposal_only=kernel(pi,pd);conditioned=kernel(pid,pd)
    assert pi[correct]<pass_k(p[correct],4)<pid[correct]
    result=dict(two_outcome_counterexample=counterexample,
        fixed_target_proposal_invariance=dict(base_success=p[correct],base_pass4=pass_k(p[correct],4),
            original_power_success=pi[correct],reference_proposal_only_stationary_success=pi[correct],
            reference_conditioned_power_success=pid[correct],
            original_kernel=old,reference_proposal_kernel=proposal_only,conditional_kernel=conditioned),
        scope='Finite-state identities only; no benchmark accuracy or Agent mixing guarantee')
    # Exhaustively check a uniform reward-error lower bound on this binary toy.
    beta=2.5;epsilon=.1
    lower=sigmoid(logit(s)+beta*(1-2*epsilon))
    for wrong in (-epsilon,0,epsilon):
        for right in (1-epsilon,1,1+epsilon):
            assert reward_tilt(base,[wrong,right],beta)[1]>=lower-1e-14
    result['approximate_reward_bound']=dict(beta=beta,epsilon=epsilon,lower_success=lower,
        required_beta_for_pass4=(logit(b)-logit(s))/(1-2*epsilon),
        assumptions='Uniform reward error <=epsilon across ALL possible trajectories; unknown for real references')
    return result


if __name__=='__main__':
    result=verify()
    Path('artifacts/reference_power_math_checks_20261005.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='fixed_target_proposal_invariance'},indent=2))
