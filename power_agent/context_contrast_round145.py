"""Bounded full/short-context density contrast; no success-Q interpretation."""
import math
from power_agent.full_support_value_math_round138 import conditional_update

def contrast_scores(probabilities,short_context_features,clip=2.):
    differences=[math.log(p)-weak for p,weak in zip(probabilities,short_context_features,strict=True)]
    center=sum(p*x for p,x in zip(probabilities,differences,strict=True))
    return [max(-clip,min(clip,x-center)) for x in differences]

def contrast_target(probabilities,short_context_features,token_ids,stop_ids=(248044,248046)):
    indices=[i for i,a in enumerate(token_ids) if a not in stop_ids]
    mass=sum(probabilities[i] for i in indices)
    conditional=[probabilities[i]/mass for i in indices]
    scores=contrast_scores(conditional,[short_context_features[i] for i in indices])
    guided=conditional_update(conditional,scores,1.,'exponential')['guided_conditional']
    target=list(probabilities);full_scores=[0.]*len(probabilities)
    for i,q,value in zip(indices,guided,scores,strict=True):target[i]=mass*q;full_scores[i]=value
    return full_scores,target
