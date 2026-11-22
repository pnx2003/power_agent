"""Finite latent-state audits for public signals; no deployed judge calibration."""
import json
from datetime import datetime,timezone

import numpy as np
from scripts.run_research_expanded_boundary import ROOT


def audit():
    rng=np.random.default_rng(2026101201);max_identity=0.;minimum_oracle_gain=1.;posterior_error=0.
    for _ in range(1024):
        nstates,nactions,nsignals=4,3,5
        belief=rng.dirichlet(np.ones(nstates));signal=np.array([rng.dirichlet(np.ones(nsignals)) for _ in range(nstates)])
        utility=rng.random((nstates,nactions));base=rng.dirichlet(np.ones(nactions))
        joint=belief[:,None]*signal;signal_mass=joint.sum(axis=0)
        value=joint.T@utility/signal_mass[:,None]
        informed=np.sum(signal_mass*value.max(axis=1));blind=np.max(belief@utility)
        baseline=float((belief@utility)@base)
        actual=np.array([rng.dirichlet(np.ones(nactions)) for _ in range(nsignals)])
        regret=np.sum(signal_mass*(value.max(axis=1)-np.sum(actual*value,axis=1)))
        measured=np.sum(signal_mass*np.sum(actual*value,axis=1))-baseline
        identity=informed-baseline-regret
        max_identity=max(max_identity,abs(measured-identity))
        minimum_oracle_gain=min(minimum_oracle_gain,informed-blind)
        assert informed>=blind-1e-12 and abs(measured-identity)<1e-12
        s,a,b=rng.uniform(.001,.999,size=3);z=s*a+(1-s)*b
        accepted=s*a/z
        enumerated=(s*a)/(s*a+(1-s)*b)
        posterior_error=max(posterior_error,abs(accepted-enumerated))
        assert (accepted>s)==(a>b)
        lam=rng.uniform(0,8);e=np.exp(lam)
        tilted=s*(1+(e-1)*a)/(1+(e-1)*z)
        weights=np.array([s*a,s*(1-a),(1-s)*b,(1-s)*(1-b)])*np.array([e,1,e,1])
        posterior_error=max(posterior_error,abs(tilted-weights[:2].sum()/weights.sum()))
        assert (tilted>s)==(a>b)
    # More information does not fix an incorrect decision rule.
    bad=dict(belief=[.5,.5],perfect_signal=True,blind_success=.5,
        oracle_signal_success=1.,actual_signal_policy_success=0.,decision_regret=1.)
    # Aggregate outcome association can come from task difficulty while every
    # same-task useful action comparison is reversed.
    q=np.array([.90,.99,.01,.10]);scores=np.array([.95,.90,.15,.10]);mass=np.full(4,.25)
    successes=mass*q;failures=mass*(1-q)
    auc=float(sum(successes[i]*failures[j]*(float(scores[i]>scores[j])+.5*float(scores[i]==scores[j]))
        for i in range(4) for j in range(4))/(successes.sum()*failures.sum()))
    baseline=float(mass@q);greedy=float(.5*q[0]+.5*q[2])
    assert auc>.8 and greedy<baseline and q[0]<q[1] and q[2]<q[3]
    confounding=dict(task_probability=[.5,.5],action_probability=[.5,.5],
        true_success_values=q.reshape(2,2).tolist(),process_scores=scores.reshape(2,2).tolist(),
        aggregate_realized_outcome_AUC=auc,baseline_success=baseline,
        score_greedy_success=greedy,advantage=greedy-baseline,
        within_task_directions_correct=0,
        implication='Aggregate terminal AUC does not bound same-state action-value error or policy improvement.')
    return dict(at=datetime.now(timezone.utc).isoformat(),passed=True,finite_cases=1024,
        maximum_information_regret_identity_error=max_identity,
        minimum_observed_oracle_information_gain=minimum_oracle_gain,
        maximum_binary_signal_posterior_identity_error=posterior_error,
        wrong_signal_decision_counterexample=bad,
        task_difficulty_AUC_counterexample=confounding,
        rare_event_example=dict(proposal_success=.001,perfect_public_test=True,
            accepted_success=1.,expected_unbounded_full_attempts=1000),
        scope='Constructed known latent-state distributions only. Information oracle and public-test sensitivity/specificity not measured in deployed actors. Full-trajectory acceptance is an offline/free posterior argument, not a causal agent transition theorem.')


if __name__=='__main__':
    out=audit();path=ROOT/'artifacts/public_signal_information_value_math_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
