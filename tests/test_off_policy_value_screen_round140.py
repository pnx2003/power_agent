import itertools

import pytest

from power_agent.full_support_value_math_round138 import conditional_update
from power_agent.off_policy_value_screen_round140 import evaluate_trace

@pytest.mark.parametrize('kind',['exponential','success_moment'])
def test_is_dr_and_all_gradient_forms_match_exact_stochastic_tree(kind):
    root=[.7,.3];children=[[.2,.8],[.4,.6]]
    guesses=[[.6,.2],[.1,.95],[.8,.3]]
    rewards=[[.1,.7],[.9,.2]]
    def mixture(p,v,alpha):
        q=conditional_update(p,v,4.,kind)['guided_conditional']
        return [(1-alpha)*x+alpha*y for x,y in zip(p,q)]
    def actual(alpha):
        q=mixture(root,guesses[0],alpha)
        return sum(q[a]*mixture(children[a],guesses[a+1],alpha)[b]*rewards[a][b] for a,b in itertools.product(range(2),repeat=2))
    original=actual(0.)
    derivative=(actual(1e-6)-actual(-1e-6))/2e-6
    for alpha in [0.,.01,.2,1.]:
        totals={key:0. for key in ['ordinary_IS_difference','DR_difference','gradient_raw','gradient_state_baseline','gradient_DR']}
        for a,b in itertools.product(range(2),repeat=2):
            trace=[dict(probabilities=root,values=guesses[0],selected_index=a),dict(probabilities=children[a],values=guesses[a+1],selected_index=b)]
            estimates=evaluate_trace(trace,rewards[a][b],kind=kind,alpha=alpha)
            for key in totals:totals[key]+=root[a]*children[a][b]*estimates[key]
        assert totals['ordinary_IS_difference']==pytest.approx(actual(alpha)-original)
        assert totals['DR_difference']==pytest.approx(actual(alpha)-original)
        for key in ['gradient_raw','gradient_state_baseline','gradient_DR']:
            assert totals[key]==pytest.approx(derivative,abs=1e-9)

def test_no_intervention_trace_has_identity_likelihood_and_zero_difference():
    result=evaluate_trace([],1.)
    assert result['weight']==1.
    assert result['ordinary_IS_difference']==result['DR_difference']==result['gradient_raw']==0.

def test_state_conditioned_brier_identity_is_about_action_information():
    p=[.7,.3];truth=[.2,.8];estimate=[.1,.7]
    baseline=sum(x*y for x,y in zip(p,estimate))
    true_mean=sum(x*y for x,y in zip(p,truth))
    variance=sum(x*(y-baseline)**2 for x,y in zip(p,estimate))
    covariance=sum(x*(v-baseline)*(q-true_mean) for x,v,q in zip(p,estimate,truth))
    improvement=0.
    for probability,q,v in zip(p,truth,estimate):
        for reward,chance in [(0.,1-q),(1.,q)]:
            improvement+=probability*chance*((baseline-reward)**2-(v-reward)**2)
    assert improvement==pytest.approx(2*covariance-variance)

def test_dr_remains_exact_with_different_policy_scores_and_control_predictions():
    p=[.8,.2];scores=[-.2,.7];control=[.5,.4];rewards=[.1,.9];alpha=.3
    target=conditional_update(p,scores,1.,'exponential')['guided_conditional']
    truth=alpha*sum((q-x)*r for x,q,r in zip(p,target,rewards))
    estimates=[evaluate_trace([dict(probabilities=p,values=scores,control_values=control,selected_index=i)],r,strength=1.,alpha=alpha)
        for i,r in enumerate(rewards)]
    assert sum(x*e['DR_difference'] for x,e in zip(p,estimates))==pytest.approx(truth)
    assert sum(x*e['ordinary_IS_difference'] for x,e in zip(p,estimates))==pytest.approx(truth)
