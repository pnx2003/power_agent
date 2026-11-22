"""Independent coin enumeration and algebra review; static toy only."""
import itertools
import json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

ROOT=Path('/cpfs01/pnx/power_agent')


def independent_chain(p,q,c):
    states=list(itertools.product(range(len(p)),[0,1]))
    coin=lambda i,b:q[i] if b else 1-q[i]
    rho=np.array([p[i]*coin(i,b)for i,b in states])
    weights=np.array([1+c*b for i,b in states])
    target=rho*weights/(1+c*np.dot(p,q))
    kernel=np.zeros((len(states),len(states)))
    for x,(i,b)in enumerate(states):
        for y,(j,d)in enumerate(states):
            proposal=p[j]*coin(j,d)
            accepted=min(1.,(1+c*d)/(1+c*b))
            kernel[x,y]+=proposal*accepted
            kernel[x,x]+=proposal*(1-accepted)
    # Independently integrate TWO new coins rather than importing root's
    # simplified formula or the stored auxiliary kernel.
    mcwm=np.zeros((len(p),len(p)))
    for i,j,b,d in itertools.product(range(len(p)),range(len(p)),[0,1],[0,1]):
        probability=coin(i,b)*p[j]*coin(j,d)
        accepted=min(1.,(1+c*d)/(1+c*b))
        mcwm[i,j]+=probability*accepted
        mcwm[i,i]+=probability*(1-accepted)
    return rho,target,kernel,mcwm


def main():
    original=json.loads((ROOT/'artifacts/round24_noisy_mh_verification_20261012.json').read_text())
    maximum={k:0. for k in ['row_sum','stationarity','detailed_balance','marginal','fresh_one_step_gain','MCWM_closed_form']}
    cases=0
    for qs in itertools.product([.05,.25,.5,.75,.95],repeat=3):
        for ps in [[1/3]*3,[.1,.2,.7],[.25,.5,.25]]:
            for c in [.01,1.,9.]:
                p=np.array(ps);q=np.array(qs);rho,target,kernel,mcwm=independent_chain(p,q,c)
                mu=np.dot(p,q);var=np.dot(p,q*q)-mu*mu
                closed=np.array([[p[j]*(1-c/(1+c)*q[i]*(1-q[j]))for j in range(len(p))]for i in range(len(p))])
                closed[np.diag_indices(len(p))]+=1-closed.sum(axis=1)
                errors=dict(row_sum=max(np.max(np.abs(kernel.sum(axis=1)-1)),np.max(np.abs(mcwm.sum(axis=1)-1))),
                    stationarity=np.max(np.abs(target@kernel-target)),
                    detailed_balance=np.max(np.abs(target[:,None]*kernel-target[None,:]*kernel.T)),
                    marginal=np.max(np.abs(target.reshape(-1,2).sum(axis=1)-p*(1+c*q)/(1+c*mu))),
                    fresh_one_step_gain=abs((rho@kernel)@np.repeat(q,2)-mu-c/(1+c)*var),
                    MCWM_closed_form=np.max(np.abs(mcwm-closed)))
                for key,value in errors.items():maximum[key]=max(maximum[key],float(value))
                cases+=1
    edge_cases=0
    for qs in itertools.product([0.,.5,1.],repeat=3):
        for ps in [[1/3]*3,[0.,1.,0.]]:
            for c in [0.,1.,9.]:
                p=np.array(ps);q=np.array(qs);rho,target,kernel,_=independent_chain(p,q,c)
                mu=p@q
                assert np.max(np.abs(target@kernel-target))<1e-12
                assert abs((rho@kernel)@np.repeat(q,2)-mu-c/(1+c)*(p@(q*q)-mu*mu))<1e-12
                edge_cases+=1
    p=np.array([.5,.5]);q=np.array([.1,.9]);c=9.
    rho,target,kernel,mcwm=independent_chain(p,q,c)
    intended=target.reshape(-1,2).sum(axis=1)
    # Two-state stationary probability from opposing fluxes, not root solver.
    refreshed=np.array([mcwm[1,0],mcwm[0,1]])/(mcwm[1,0]+mcwm[0,1])
    tv=float(np.abs(refreshed-intended).sum()/2)
    assert cases==original['cases']==1125 and max(maximum.values())<1e-12
    assert np.allclose(refreshed,original['counterexample']['refreshed_scores_stationary'],atol=1e-14)
    assert abs(tv-original['counterexample']['stationary_TV'])<1e-14
    report=dict(at=datetime.now(timezone.utc).isoformat(),passed=True,main_cases=cases,additional_zero_coin_and_c_zero_cases=edge_cases,
        independent_maximum_residuals=maximum,
        derivation=dict(domain='Finite p probability vector, 0<=Qi<=1, c>=0; static proposal and independent Bernoulli coins',
            extended_proposal='rho(i,z)=p_i Q_i^z(1-Q_i)^(1-z)',
            extended_target='rho(i,z)(1+c z)/(1+c mu), mu=sum_i p_i Q_i',
            detailed_balance='Independent proposal rho; accepted flux is rho(x)rho(y)min(w_x,w_y)/(1+c mu), symmetric in x,y. Rejected state retains the previous coin.',
            marginal='pi_i=p_i(1+c Q_i)/(1+c mu)',
            one_step='Starting X~p and stored Zx~Bern(QX), proposing Y~p and independent Zy: only Zx=1,Zy=0 causes rejection, probability c/(1+c). E[(QY-QX)Zx(1-Zy)]=mu^2-Ep[Q^2]=-VarpQ; fresh-continuation gain is c/(1+c)VarpQ.',
            reward_condition='Fresh selected continuation reward conditional on selected index has mean Qi independently of scoring coins/selection randomness. Reusing the score coin as observed outcome is a different quantity.',
            MCWM='Redrawing incumbent score every iteration changes the index kernel: off-diagonal Kij=p_j[1-c/(1+c)Qi(1-Qj)]; it need not have the intended tilted stationary law.'),
        counterexample=dict(p=p.tolist(),Q=q.tolist(),c=c,intended=intended.tolist(),
            enumerated_MCWM=mcwm.tolist(),refreshed_stationary=refreshed.tolist(),TV=tv,
            original_assertion_threshold_05_invalid_for_this_counterexample=True,
            actual_TV_gt_01=True,counterexample_inputs_unchanged=True,
            intended_success=float(intended@q),MCWM_success=float(refreshed@q)),
        actor_calls=0,API_calls=0,VM_calls=0,labels_read=False,heldout_read=False,
        real_agent_or_fair_cost_gain_proven=False,official_hidden_online_scoring_allowed=False,
        omitted_costs=['Proposal/candidate generation','independent same-law Bernoulli scoring continuations',
            'retained score and environment/checkpoint state','selected independent fresh continuation','queue/time/VM/scoring costs'],
        actual_agent_limitations='Stationary static toy. Actual state/environment restoration, estimator law, candidate proposal corrections, resource/deadline/cost transport and online permissible score construction remain required.',
        root_files_modified=False)
    path=ROOT/'artifacts/round24_noisy_mh_independent_review_20261012.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(report=str(path),cases=cases,edge_cases=edge_cases,passed=True,max_residual=max(maximum.values()),TV=tv)))


if __name__=='__main__':main()
