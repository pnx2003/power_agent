"""Finite conditional audit of stored versus refreshed success-coin MH.

All Q values and success coins here are declared toy distributions. No hidden
official verifier is usable as an online agent score, and costs are not modeled.
"""
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path('/cpfs01/pnx/power_agent')


def matrices(p, q, c):
    # Extended state is (candidate index, stored independent Bernoulli coin).
    rho = np.array([p[i]*prob for i in range(len(p))
                    for prob in [1-q[i], q[i]]])
    w = np.tile([1., 1.+c], len(p))
    target = rho*w/np.sum(rho*w)
    transition = np.zeros((len(rho), len(rho)))
    for i, j in itertools.product(range(len(rho)), repeat=2):
        transition[i, j] = rho[j]*min(1., w[j]/w[i])
    transition[np.diag_indices(len(rho))] += 1-transition.sum(axis=1)
    # MC-within-MH: incumbent score is independently redrawn every iteration.
    noisy = np.array([[p[j]*(1-c/(1+c)*q[i]*(1-q[j]))
                       for j in range(len(p))] for i in range(len(p))])
    noisy[np.diag_indices(len(p))] += 1-noisy.sum(axis=1)
    return rho, target, transition, noisy


def stationary(matrix):
    a = matrix.T-np.eye(len(matrix))
    a[-1] = 1
    b = np.zeros(len(matrix)); b[-1] = 1
    return np.linalg.solve(a, b)


def main():
    maximum = dict(stationarity=0., detailed_balance=0., marginal=0., first_step=0.)
    cases = 0
    for q0 in itertools.product([.05, .25, .5, .75, .95], repeat=3):
        for p0 in [[1/3]*3, [.1,.2,.7], [.25,.5,.25]]:
            for c in [.01, 1., 9.]:
                p, q = np.array(p0), np.array(q0)
                rho, target, transition, noisy = matrices(p, q, c)
                marginal = target.reshape(-1,2).sum(axis=1)
                expected = p*(1+c*q)/(1+c*(p@q))
                gain = (rho@transition)@np.repeat(q,2)-p@q
                exact = c/(1+c)*np.sum(p*(q-p@q)**2)
                errors = dict(stationarity=np.max(np.abs(target@transition-target)),
                    detailed_balance=np.max(np.abs(target[:,None]*transition-target[None,:]*transition.T)),
                    marginal=np.max(np.abs(marginal-expected)), first_step=abs(gain-exact))
                for key, value in errors.items():maximum[key]=max(maximum[key],float(value))
                cases += 1
    p=np.array([.5,.5]);q=np.array([.1,.9]);c=9.
    rho,target,transition,noisy=matrices(p,q,c)
    intended=target.reshape(-1,2).sum(axis=1)
    refreshed=stationary(noisy)
    assert max(maximum.values()) < 1e-12
    assert np.max(np.abs(refreshed-intended)) > .01
    report=dict(at=datetime.now(timezone.utc).isoformat(),cases=cases,passed=True,
        maximum_absolute_errors=maximum,
        counterexample=dict(p=p.tolist(),Q=q.tolist(),c=c,
            intended_success_tilt=intended.tolist(),
            refreshed_scores_stationary=refreshed.tolist(),
            stationary_TV=float(np.sum(np.abs(intended-refreshed))/2),
            retained_score_success=float(intended@q),refreshed_score_success=float(refreshed@q)),
        exact_first_step='c/(1+c) Var_p(Q), for independent auxiliary Bernoulli(Q) scores and a new continuation independent of the score given index',
        cost_scope='Candidate generation, independent same-law success coins, score retention and selected fresh continuation must all be charged; no costs measured here',
        actor_calls=0,API_model_calls=0,heldout_read=False,
        is_real_agent_gain=False,online_official_hidden_verifier_permitted=False,
        source='https://arxiv.org/abs/0903.5480')
    out=ROOT/'artifacts/round24_noisy_mh_verification_20261012.json'
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(output=str(out),cases=cases,errors=maximum,counterexample=report['counterexample'])))


if __name__=='__main__':main()
