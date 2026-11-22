"""Verify a supervised, paired-continuation ranking objective, not actor RL."""
import json
from pathlib import Path
import numpy as np


def optimal_loss(u,v):
    total=u+v
    return (u*np.log(total/u) if u else 0.)+(v*np.log(total/v) if v else 0.)


def verify():
    rng=np.random.default_rng(2026101119)
    rows=[]
    for case in range(256):
        prior=rng.dirichlet(np.ones(3));q=rng.uniform(.02,.98,3)
        scores=rng.normal(0,2,3)
        # f(X,Y)>0 predicts that the proposed Y has greater continuation Q.
        f=scores[None,:]-scores[:,None]
        delta=q[None,:]-q[:,None]
        accept=np.where(f>0,1.,np.where(f<0,0.,.5))
        gain=float(np.sum(prior[:,None]*prior[None,:]*accept*delta))
        oracle=.5*float(np.sum(prior[:,None]*prior[None,:]*abs(delta)))
        regret=oracle-gain
        for coupling in (0.,.5,1.):
            lo=np.maximum(0.,q[:,None]+q[None,:]-1)
            hi=np.minimum(q[:,None],q[None,:])
            joint11=lo+coupling*(hi-lo)
            positive=q[None,:]-joint11
            negative=q[:,None]-joint11
            # Equal-label observations have zero loss but remain in the group
            # denominator; do not normalize each group by observed mixed pairs.
            loss=positive*np.logaddexp(0,-f)+negative*np.logaddexp(0,f)
            best=np.array([[optimal_loss(positive[x,y],negative[x,y]) for y in range(3)] for x in range(3)])
            weights=prior[:,None]*prior[None,:]
            excess=float(np.sum(weights*(loss-best)))
            mixed=float(np.sum(weights*(positive+negative)))
            bound=float(np.sqrt(2*mixed*max(0.,excess)))
            assert regret>=-1e-12
            assert regret<=bound+1e-12
            # Pair-conditional means identify the ordering even with correlated
            # labels. Only independent labels imply additive logit-Q strengths.
            assert np.max(abs(positive-negative-delta))<1e-12
            rows.append(dict(case=case,coupling=coupling,oracle_same_resource_gain=oracle,
                learned_same_resource_gain=gain,value_weighted_regret=regret,
                pair_logistic_excess_risk=excess,mixed_outcome_probability=mixed,
                regret_upper_bound=bound))
        independent11=q[:,None]*q[None,:]
        log_odds=np.log((q[None,:]-independent11)/(q[:,None]-independent11))
        logit=np.log(q/(1-q))
        assert np.max(abs(log_odds-(logit[None,:]-logit[:,None])))<1e-12

    q=np.array([.2,.5,.8])
    joints=np.array([[0.,.1,.1],[.1,0.,.4],[.1,.4,0.]])
    adjacent=np.log((q[1]-.1)/(q[0]-.1))+np.log((q[2]-.4)/(q[1]-.4))
    direct=np.log((q[2]-.1)/(q[0]-.1))
    assert abs(adjacent-direct)>.1
    report=dict(passed=True,exact_cases=len(rows),
        pair_target='T=R_Y-R_X. Minimize 1[T=1] softplus(-f)+1[T=-1] softplus(f), with planned group weights fixed before labels; equal-label pairs retain their denominator and contribute zero loss.',
        population_identification='u=P(T=1|h,X,Y),v=P(T=-1|h,X,Y). u-v=Q(Y)-Q(X). The unrestricted optimal f=log(u/v) has the correct sign. For pair-conditionally independent labels, f=logit(Q(Y))-logit(Q(X)); state-only offsets cancel.',
        conditional_regret_bound='For an antisymmetric score and one hard reference update, G=.5 E|Delta|-Regret, Regret<=sqrt(2 E[u+v] * (L(f)-L_pair_optimal)). This is a population conditional statement; the optimal loss and oracle gap are not identified by one observed pair.',
        correlated_label_nonpotential_example=dict(q=q.tolist(),joint11_offdiagonal=joints.tolist(),
            sum_adjacent_optimal_logits=float(adjacent),direct_optimal_logit=float(direct),
            note='Signs remain ordered by Q, but pair-optimal logits need not be differences of a single scalar potential under general label correlation. Do not infer a Bradley-Terry or Gibbs target from antisymmetry alone.'),
        limitations='Matching actual checkpoint/policy/resources, pair-conditional unbiased labels and frozen heldout evaluation are required. Expressive learner and actual fit quality are unproven. Normalizing separately by only each group mixed outcomes changes its intended weighting. One-boundary guide continuation only; deduct actual deployment resource opportunity cost. Current data provide no fitted or positive-certified method.',rows=rows)
    Path('artifacts/paired_outcome_learning_math_20261011.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}))


if __name__=='__main__':verify()
