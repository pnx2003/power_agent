"""Likelihood-ratio checks of an already fixed value policy.

These identities require complete fixed-cohort logging and a common transition
and resource law. Interim benchmark statistics are exploratory, not certificates.
"""
import math

from power_agent.full_support_value_math_round138 import conditional_update

def evaluate_trace(decisions,reward,*,kind='exponential',strength=4.,alpha=1.):
    delta=[];baseline=[];advantages=[];chosen=[]
    for decision in decisions:
        p=decision['probabilities'];v=decision['values'];a=decision['selected_index']
        control=decision.get('control_values',v)
        q=decision.get('target_probabilities')
        if q is None:q=conditional_update(p,v,strength,kind)['guided_conditional']
        delta.append(q[a]/p[a]-1.)
        baseline.append(sum(x*y for x,y in zip(p,control,strict=True)))
        advantages.append(sum((z-x)*y for x,z,y in zip(p,q,control,strict=True)));chosen.append(control[a])
    logweight=0.;cumulative_delta=0.
    dr_difference=alpha*advantages[0] if decisions else 0.
    gradient_dr=sum(advantages)
    for i,d in enumerate(delta):
        logweight+=math.log1p(alpha*d);weight=math.exp(logweight);cumulative_delta+=d
        terminal=i==len(delta)-1
        r=reward if terminal else 0.
        next_base=0. if terminal else baseline[i+1]
        next_gain=0. if terminal else advantages[i+1]
        residual=r+next_base-chosen[i]
        dr_difference+=weight*(residual+alpha*next_gain)-residual
        gradient_dr+=cumulative_delta*residual
    weight=math.exp(logweight)
    return dict(weight=weight,ordinary_IS_difference=reward*(weight-1.),DR_difference=dr_difference,
        gradient_raw=reward*sum(delta),gradient_state_baseline=sum(d*(reward-b) for d,b in zip(delta,baseline,strict=True)),
        gradient_DR=gradient_dr,sites=len(decisions))
