import json
from datetime import datetime,timezone
import numpy as np
from power_agent.policy_transport_regret import ordinal_regret
from scripts.run_research_expanded_boundary import ROOT


def main():
    rng=np.random.default_rng(20261011015);errors=[];threshold_errors=[]
    for case in range(1024):
        n=int(rng.integers(2,9));p=rng.dirichlet(np.ones(n));q=rng.dirichlet(np.ones(n))
        if case%2:q=rng.dirichlet(np.ones(n),size=n)
        r=rng.random(n);v=rng.random(n);decision=rng.random((n,n));eligible=rng.random((n,n))>.1
        costs=rng.random((n,n))*.2
        result=ordinal_regret(p,q,r,v,decision,eligible,costs);errors.append(result['identity_error'])
        full_mass=p[:,None]*r[:,None]*(q[None,:] if q.ndim==1 else q)
        mass=full_mass*eligible
        direct=float(np.sum(mass*decision*(v[None,:]-v[:,None]))-np.sum(full_mass*costs))
        assert abs(direct-result['resource_adjusted_advantage'])<1e-12
        e=float(rng.random());d=np.where(v[None,:]>v[:,None],1-e,e)
        noisy=ordinal_regret(p,q,r,v,d,eligible)
        error=abs(noisy['same_resource_advantage']-(noisy['oracle_gain']-e*noisy['absolute_value_difference_mass']))
        threshold_errors.append(error);assert error<1e-12
    v=np.array([0.,1.]);e=.001;d=np.where(v[None,:]>v[:,None],1-e,e)
    bad=ordinal_regret([.01,.99],[.99,.01],[1.,1.],v,d)
    assert bad['same_resource_advantage']<0
    bad.update(uniform_nontie_direction_accuracy=1-e,
        maximum_uniform_error_for_positive_advantage=bad['oracle_gain']/bad['absolute_value_difference_mass'])
    outside=ordinal_regret([1.],[1.],[1.],[0.],[[0.]],[[False]],[[.25]])
    assert outside['same_resource_advantage']==0 and outside['resource_adjusted_advantage']==-.25
    out=dict(at=datetime.now(timezone.utc).isoformat(),passed=True,finite_cases=1024,primary_conditioned_proposal_cases=512,
        max_regret_identity_error=max(errors),max_uniform_error_threshold_identity_error=max(threshold_errors),
        high_accuracy_negative_advantage_counterexample=bad,
        outside_eligible_support_still_charged=outside,
        real_critic_error_measured=False,real_Q_identified=False,
        scope='Exact constructed population identities. Opportunity cost in reward-value units, not dollars. Invalid verdict corresponds to choosing primary, not an uncharged failure.')
    path=ROOT/'artifacts/arbitrary_proposal_regret_math_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':main()
