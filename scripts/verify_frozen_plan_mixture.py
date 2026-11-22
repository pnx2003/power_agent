"""Exact small stochastic environments: a plan sampled once differs from stepwise mixing."""
from datetime import datetime,timezone
from itertools import product
import json

import numpy as np
from scripts.probe_public_agent_rrm import ROOT


def paths(policies,environment):
    rows=[]
    for bits in product(range(2),repeat=6):
        state=0;densities=np.ones(len(policies));envmass=1.
        history=[]
        for t in range(3):
            a,next_state=bits[2*t:2*t+2]
            densities*=policies[:,t,state,a]
            envmass*=environment[t,state,a,next_state]
            history.append((t,state,a,next_state));state=next_state
        rows.append((history,densities*envmass,float(state==1 and all(x[2]==1 for x in history))))
    return rows


def audit():
    rng=np.random.default_rng(2026101401);maxchain=0.;maxis=0.;minkl=1.
    for _ in range(128):
        policies=rng.dirichlet(np.ones(2),size=(3,3,2))
        environment=rng.dirichlet(np.ones(2),size=(3,2,2))
        epsilon=.1;kappa=np.array([epsilon,.4,.5]);records=paths(policies,environment)
        q=[];p0=[];components=[];rewards=[]
        for history,masses,reward in records:
            expected=float(kappa@masses)
            posterior=kappa.copy();chain=1.
            for t,s,a,ns in history:
                probs=policies[:,t,s,a];conditional=float(posterior@probs)
                chain*=conditional*environment[t,s,a,ns]
                posterior=posterior*probs/conditional
            maxchain=max(maxchain,abs(expected-chain));assert abs(expected-chain)<1e-12
            assert masses[0]/expected<=1/epsilon+1e-10
            q.append(expected);p0.append(masses[0]);components.append(masses);rewards.append(reward)
        q=np.array(q);p0=np.array(p0);components=np.array(components);rewards=np.array(rewards)
        assert abs(q.sum()-1)<1e-12
        importance=float(q@(p0/q*rewards));base=float(p0@rewards)
        maxis=max(maxis,abs(importance-base));assert abs(importance-base)<1e-12
        mixture_kl=float(q@np.log(q/p0))
        upper=sum(kappa[c]*float(components[:,c]@np.log(components[:,c]/p0)) for c in range(3))
        minkl=min(minkl,upper-mixture_kl);assert mixture_kl<=upper+1e-12
    horizon=12;once=.5*.99**horizon+.5*.01**horizon;step=.5**horizon
    return dict(at=datetime.now(timezone.utc).isoformat(),passed=True,stochastic_environments=128,
        paths_per_environment=64,maximum_posterior_chain_error=maxchain,
        maximum_IS_identity_error=maxis,minimum_KL_convexity_slack=minkl,
        base_component_mass=.1,maximum_reference_over_proposal_ratio_bound=10.,
        coherent_mode_example=dict(horizon=horizon,frozen_plan_all_one_probability=once,
            independently_remixed_all_one_probability=step,rare_trajectory_enrichment=once/step,
            success_gain_claim=False),
        scope='Known finite policy/dynamics arrays only. One sampled plan remains fixed for the episode; posterior plan mass updates when conditioning on history. No estimated likelihoods or oracle values in deployed Qwen. Every component preserves the same environment conditional transitions. Positive task improvement requires useful component modes and is not implied by these identities.')


if __name__=='__main__':
    out=audit();(ROOT/'artifacts/frozen_plan_mixture_math_20261011.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
