"""Independent population checks, including selection-information/W-law limits."""
import json
import math
import random
from pathlib import Path


def softplus(x):return max(x,0)+math.log1p(math.exp(-abs(x)))
def expectation(weights,values):return sum(w*x for w,x in zip(weights,values))
def distribution(rng,n):
    xs=[rng.expovariate(1) for _ in range(n)];total=sum(xs)
    return [x/total for x in xs]
def tv(p,q):return .5*sum(abs(x-y)for x,y in zip(p,q))


def verify():
    rng=random.Random(2026101219);grades=[0,.25,.5,1];cases=0
    for _ in range(512):
        mu=distribution(rng,5);nu=distribution(rng,5)
        u=[];v=[];qx=[];qy=[];collected_qx=[];eps=[];selected_eps=[];loss=[];opt=[];a=[]
        for state in range(5):
            joint=distribution(rng,16);deployment=distribution(rng,16)
            uc=sum(joint[i*4+j]*max(grades[j]-grades[i],0)for i in range(4)for j in range(4))
            vc=sum(joint[i*4+j]*max(grades[i]-grades[j],0)for i in range(4)for j in range(4))
            ex=[sum(joint[i*4+j]for j in range(4))for i in range(4)]
            ey=[sum(joint[i*4+j]for i in range(4))for j in range(4)]
            dx=[sum(deployment[i*4+j]for j in range(4))for i in range(4)]
            dy=[sum(deployment[i*4+j]for i in range(4))for j in range(4)]
            f=rng.uniform(-12,12);w=uc+vc;eta=uc/w if w else .5
            optimal=-uc*math.log(eta)-vc*math.log1p(-eta) if uc and vc else 0
            u.append(uc);v.append(vc);qx.append(expectation(dx,grades));qy.append(expectation(dy,grades));eps.append(tv(ex,dx)+tv(ey,dy))
            collected_qx.append(expectation(ex,grades));selected_eps.append((1-int(f>=0))*tv(ex,dx)+int(f>=0)*tv(ey,dy))
            loss.append(uc*softplus(-f)+vc*softplus(f));opt.append(optimal);a.append(int(f>=0))
        delta=[x-y for x,y in zip(u,v)];gstar=expectation(mu,[max(x,0)for x in delta])
        rbound=math.sqrt(max(0,2*expectation(mu,[x+y for x,y in zip(u,v)])*expectation(mu,[x-y for x,y in zip(loss,opt)])))
        assert gstar-expectation(mu,[x*y for x,y in zip(a,delta)])<=rbound+1e-12
        chosen_eps=expectation(mu,[x*y for x,y in zip(a,eps)])
        selected=[(1-z)*x+z*y for z,x,y in zip(a,qx,qy)]
        full_reference=.45
        same_net=expectation(mu,selected)-full_reference
        opportunity_source=full_reference-expectation(mu,qx)
        assert same_net>=gstar-rbound-chosen_eps-opportunity_source-1e-12
        # Conditional tail transport alone does not cover W-law displacement.
        tau=tv(mu,nu);shifted_net=expectation(nu,selected)-full_reference
        assert shifted_net>=gstar-rbound-chosen_eps-opportunity_source-tau-1e-12
        opportunity_deploy=full_reference-expectation(nu,qx)
        assert shifted_net>=gstar-rbound-chosen_eps-opportunity_deploy-2*tau-1e-12
        collected_primary_opportunity=full_reference-expectation(mu,collected_qx)
        assert shifted_net>=gstar-rbound-expectation(mu,selected_eps)-collected_primary_opportunity-tau-1e-12
        cases+=1
    mu=[.9,.1];nu=[.1,.9];qx=[.1,.4];qy=[.9,.2];a=[1,0];full=.5
    gc=expectation(mu,[.8,0]);sd=full-expectation(nu,qx);sc=full-expectation(mu,qx)
    selected=expectation(nu,[.9,.4]);net=selected-full
    w_shift_counterexample=dict(collected_W_weights=mu,deployed_W_weights=nu,conditional_tail_epsilon=0,
        population_oracle_regret=0,collected_oracle_gain=gc,actual_net_gain=net,
        original_bound_using_deployment_opportunity=gc-sd,
        original_bound_using_source_opportunity=gc-sc,W_total_variation=tv(mu,nu),
        missing_W_marginal_assumption_breaks_unadjusted_bound=net<gc-sd and net<gc-sc)
    # Future outcomes make a formally measurable but unavailable selector.
    future_gain=sum(max(y-x,0)/4 for x in (0,1)for y in (0,1))
    root_readback=json.loads(Path('artifacts/directed_pair_transport_gain_math_20261011.json').read_text())
    assert root_readback['passed'] and root_readback['score_checks']==1536
    assert 'Requires the same W marginal' in root_readback['net_bound_same_W_marginal']
    assert 'Selected reward route' in root_readback['net_bound_shifted_W']
    assert root_readback['W_shift_counterexample']['actual_net_gain']>=root_readback['W_shift_counterexample']['corrected_selected_lower']
    output=dict(passed=True,independent_random_population_cases=cases,actor_calls=0,VM_calls=0,
        original_conditional_same_W_formula_valid=True,
        proof='Let w=u+v, eta=u/w. Excess weighted logistic risk is E[w KL(eta||sigmoid(f))]. Wrong-sign regret <=E[w sqrt(2 KL)] <=sqrt(2 E[w] excess). The directed paid gain identity and A-weighted epsilonX+epsilonY transport then hold for a shared W measure.',
        chosen_weighted_transport_review='Correct for gain over the deployment paid primary: A=0 cancels both arms. Signed primary-vs-full opportunity already absorbs unconditional primary transport. Do not replace it with a nonnegative monotonic-cost assumption.',
        threshold_rule_scope='The zero-excess ranking-regret theorem uses A=1[f>=0]. It does not extend unchanged to stochastic A=sigmoid(f), generic MH acceptance, or an unfitted soft ranking rule. The gain identity itself still holds for any implementable randomized selector after including its randomization in W.',
        stochastic_rule_counterexample=dict(independent_QX=.4,independent_QY=.6,u=.36,v=.16,optimal_sigmoid_score=.36/.52,excess_logistic_risk=0,
            hard_oracle_gain=.2,stochastic_sigmoid_gain=.2*.36/.52,strictly_positive_zero_excess_oracle_regret=.2-.2*.36/.52),
        selection_time_W='Current native collector stops before _turn_from_response/tool execution. Permitted W: captured initial public prefix/root state, both complete raw heads, costs/role/seeds, b and elapsed/deadline. Neither head execution observations, tail outputs, official tests nor rewards are available at this selector boundary unless deployment separately pays for and performs them.',
        W_marginal_transport_counterexample=w_shift_counterexample,
        sufficient_marginal_extension='If TV(mu_collection(W),mu_deployment(W)) <=tau, the net bound using source-primary opportunity subtracts tau (selected reward in[0,1]). If opportunity uses the deployment-primary, the directed-gain bound instead subtracts2tau (A*(QY-QX) in[-1,1]). Conditional trajectory transport epsilon does not itself prove matching W marginals.',
        future_label_leak_counterexample=dict(independent_arm_success_probabilities=[.5,.5],legitimate_pre_tail_gain=0,future_label_selector_gain=future_gain,scope='Not an algebra contradiction: the future-label selector is not implementable at the required public pre-tail boundary.'),
        native_transport_evidence='No measured conditional trajectory TV, W-law TV, expected regret or one-tail heldout performance is supplied. Concurrent two-tail versus one-tail queue/latency, scorer walltime, endpoint policy and public environment time can shift both W and post-selection tail laws.',
        corrected_root_actual_recompute=dict(script='scripts/verify_directed_pair_transport_gain.py',passed=root_readback['passed'],cases=root_readback['nonexchangeable_joint_laws'],score_checks=root_readback['score_checks'],W_shift_counterexample=root_readback['W_shift_counterexample'],
            selected_route='Independently rechecked the sharper source-collected-primary formula with E_col[(1-A)epsilonX+A epsilonY], one tau, and signed Vfull_deploy-Vprimary_collected. It is valid and distinct from the directed route using deployment-primary, A(epsilonX+epsilonY), and two tau.'),
        source_reviewed='scripts/verify_directed_pair_transport_gain.py',cohort_modified=False)
    path=Path('artifacts/directed_pair_transport_gain_independent_review_20261011.json');path.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(dict(report=str(path),passed=True,cases=cases,W_shift_counterexample=w_shift_counterexample)))


if __name__=='__main__':verify()
