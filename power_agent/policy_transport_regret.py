"""Population identities for one-proposal ordinal transport, not critic calibration."""
import numpy as np


def ordinal_regret(p,q,gate,values,choose_proposal,eligible=None,opportunity_cost=None):
    p,q,gate,values=map(lambda x:np.asarray(x,dtype=float),(p,q,gate,values))
    delta=values[None,:]-values[:,None]
    proposal=q[None,:] if q.ndim==1 else q
    full_mass=p[:,None]*gate[:,None]*proposal
    mass=full_mass
    if eligible is not None:mass=mass*np.asarray(eligible,dtype=bool)
    decision=np.asarray(choose_proposal,dtype=float)
    positive=np.maximum(delta,0);negative=np.maximum(-delta,0)
    gain=float(np.sum(mass*positive))
    false_negative=float(np.sum(mass*positive*(1-decision)))
    false_positive=float(np.sum(mass*negative*decision))
    advantage=float(np.sum(mass*delta*decision))
    # Failed/ineligible candidates can still consume resources although they
    # contribute no action improvement. Costs therefore use unmasked mass.
    cost=0. if opportunity_cost is None else float(np.sum(full_mass*np.asarray(opportunity_cost)))
    return dict(oracle_gain=gain,false_negative_regret=false_negative,
        false_positive_regret=false_positive,same_resource_advantage=advantage,
        expected_opportunity_cost=cost,resource_adjusted_advantage=advantage-cost,
        absolute_value_difference_mass=float(np.sum(mass*np.abs(delta))),
        identity_error=abs(advantage-(gain-false_negative-false_positive)))
