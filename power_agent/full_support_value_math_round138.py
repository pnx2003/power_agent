"""Mass-preserving value updates and exact native-proposal coupling.

Success guarantees additionally require true continuation-Q error bounds and
resource opportunity costs; the estimated gains below are not certificates.
"""
import math

def conditional_update(probabilities,values,strength=4.,kind='exponential'):
    mass=sum(probabilities)
    p=[x/mass for x in probabilities]
    if kind=='exponential':
        maximum=max(values)
        weights=[math.exp(strength*(v-maximum)) for v in values]
    elif kind=='success_moment':
        weights=[1.+math.expm1(strength)*v for v in values]
    else:raise ValueError(kind)
    normalizer=sum(a*b for a,b in zip(p,weights,strict=True))
    q=[a*b/normalizer for a,b in zip(p,weights,strict=True)]
    tv=.5*sum(abs(a-b) for a,b in zip(p,q,strict=True))
    gain=sum((b-a)*v for a,b,v in zip(p,q,values,strict=True))
    return dict(base_conditional=p,guided_conditional=q,support_mass=mass,
        conditional_TV=tv,full_TV=mass*tv,estimated_conditional_gain=gain,
        estimated_full_gain=mass*gain,
        critical_relative_error=gain/(2*tv) if tv>1e-15 else None)

def lower_gain(update,relative_error,opportunity_cost=0.):
    return update['estimated_full_gain']-2*relative_error*update['full_TV']-opportunity_cost

def maximum_full_tv(probabilities,strength=4.):
    """Exact max over all value assignments in[0,1], before any critic call.

    For each event A, its mass increases most when weights are exp(strength)
    on A and1 elsewhere. Enumerating subsets is cheap for top8.
    """
    mass=sum(probabilities);p=[x/mass for x in probabilities]
    coefficient=math.expm1(strength);maximum=0.
    for mask in range(1,2**len(p)-1):
        w=sum(x for i,x in enumerate(p) if mask & (1<<i))
        maximum=max(maximum,coefficient*w*(1-w)/(1+coefficient*w))
    return mass*maximum

def repair_native_proposal(proposal,candidates,update,accept_uniform,residual_uniform):
    """Maximal coupling: outside mass unchanged; one committed token, no tail."""
    if proposal not in candidates:return proposal
    index=candidates.index(proposal)
    p=update['base_conditional'];q=update['guided_conditional']
    if accept_uniform<min(1.,q[index]/p[index]):return proposal
    residual=[max(0.,b-a) for a,b in zip(p,q,strict=True)]
    threshold=residual_uniform*sum(residual);cumulative=0.
    for token,weight in zip(candidates,residual,strict=True):
        cumulative+=weight
        if threshold<cumulative:return token
    return candidates[max(range(len(residual)),key=residual.__getitem__)]
