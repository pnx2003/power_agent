"""Independent small exact committor MH audit; no learned critic or model use."""
from datetime import datetime, timezone
from fractions import Fraction as F
import json
from pathlib import Path


def evaluate(q, value):
    n = len(q); mean = sum(p*v for p,v in zip(q,value))
    variance = sum(p*(v-mean)**2 for p,v in zip(q,value))
    kernel=[]
    for i in range(n):
        row=[]
        for j in range(n):
            acceptance=F(1) if value[i] == 0 else min(F(1), value[j]/value[i])
            row.append(q[j]*acceptance)
        row[i] += 1-sum(row); assert sum(row)==1
        kernel.append(row)
    after=[sum(q[i]*kernel[i][j] for i in range(n)) for j in range(n)]
    actual=sum(p*v for p,v in zip(after,value))-mean
    pair=sum(q[i]*q[j]*(value[j]-value[i])**2/max(value[i],value[j])
        if max(value[i],value[j]) else F(0) for i in range(n) for j in range(n))/2
    assert actual==pair and actual>=variance
    stationary=None; stationary_gain=None
    if mean:
        stationary=[p*v/mean for p,v in zip(q,value)]
        assert [sum(stationary[i]*kernel[i][j] for i in range(n)) for j in range(n)]==stationary
        assert all(stationary[i]*kernel[i][j]==stationary[j]*kernel[j][i] for i in range(n) for j in range(n))
        stationary_gain=sum(p*v for p,v in zip(stationary,value))-mean
        assert stationary_gain==variance/mean
    return dict(mean=str(mean), variance=str(variance), one_step_gain=str(actual),
        one_step_reward=str(mean+actual), stationary_gain=str(stationary_gain),
        one_step_not_generally_stationary=stationary is not None and after!=stationary,
        stationary_defined=mean>0)


def main():
    root=Path('/cpfs01/pnx/power_agent')
    reference=json.loads((root/'artifacts/prefix_committor_mh_conditional_math_round36_20261012.json').read_text())
    toy=evaluate([F(4,5),F(1,5)],[F(1,10),F(9,10)])
    assert float(F(toy['mean']))==reference['baseline_success']
    assert float(F(toy['one_step_reward']))==reference['one_step_success']
    checks=[toy,evaluate([F(1,2),F(1,3),F(1,6)],[F(0),F(1,4),F(1)]),
        evaluate([F(1,2),F(1,2)],[F(0),F(0)])]
    q=[F(1,2),F(1,3),F(1,6)]; Q=[F(0),F(1,4),F(1)]
    p=[F(1,20),F(1,5),F(19,20)]; eps=F(1,20)
    mean=sum(a*b for a,b in zip(q,Q)); pmean=sum(a*b for a,b in zip(q,p))
    var=sum(a*(b-mean)**2 for a,b in zip(q,Q))
    cov=sum(a*(b-mean)*c for a,b,c in zip(q,Q,p))
    tilted=[a*b/pmean for a,b in zip(q,p)]
    gain=sum(a*b for a,b in zip(tilted,Q))-mean
    absolute_deviation=sum(a*abs(b-mean) for a,b in zip(q,Q))
    assert all(abs(a-b)<=eps for a,b in zip(Q,p))
    assert gain==cov/pmean and cov>=var-eps*absolute_deviation
    report=dict(at=datetime.now(timezone.utc).isoformat(),passed=True,small_exact_cases=checks,
        approximate_scalar_example=dict(positive_p=True,uniform_error=str(eps),covariance=str(cov),
            exact_stationary_gain=str(gain),covariance_lower_bound=str(var-eps*absolute_deviation)),
        exact_one_step_derivation='G=E[alpha(X,Z)(QZ-QX)]. Symmetrize iid X,Z: alpha_xz*delta + alpha_zx*(-delta)=delta^2/max(QX,QZ). Hence G=1/2 E[delta^2/max]>=1/2 E[delta^2]=Var since0<=Q<=1.',
        exact_stationary_derivation='For meanQ>0, detailed-balance target q_L*Q/meanQ. Its expected unchanged-tail success is E_q Q^2/meanQ, giving Var/meanQ gain.',
        zero_cases='When QX=0<QZ accept; positive to zero rejects; bothzero acceptance arbitrary with zero reward contribution. meanQ=0 makes the tilted target undefined; one-step gain remains0.',
        prefix_state_requirement='A prefix state includes actual stop/absorbing status and any native partial/continuation state needed by q. Token strings alone can conflate an already stopped response with a still-active response of exactlyL tokens.',
        unchanged_tail_requirement='Given chosen prefix, complete exactly the same original conditional response law q(y|x), then the same current agent/environment continuation. No eager prefix repair, altered masks/context/RNG law, unchosen tools or timeout-conditioned tail redraw.',
        outcome_conditioning_distinction='q_L(x)Q(x)/meanQ equals the prior prefix marginal conditional on future success, but completing its tail under original q does NOT draw the full trajectory conditioned on success. Conditional future/environment failure probabilities remain possible; the toy stationary success .653846 is below1.',
        value_target='Q_mu is exact terminal success under fixed current continuation/resources; it is neither Q_star with optimal future soft value nor an environment-reweighted Gibbs posterior.',
        estimated_score_requirement='A single measurable positive scalar p(x) defines the approximate target; pair-dependent judge winners do not. Stationary gain Cov(Q,p)/Ep requires true within-state/prior/resource covariance, not cross-task/source AUC.',
        practical_resource_warning='If actual paid common budget/deadline depends on both sampled prefixes, Q(x;b(X,Z),t(X,Z)) is generally pair-dependent and conditioned prefix draws need not be iid q_L. The fixed-resource formulas cannot then be applied by merely logging equal remaining budgets. Either impose a genuinely fixed common contract/prove the conditional law, or analyze the directed pair law separately.',
        full_budget_opportunity='Subtract the signed full-guide versus paid-resource primary opportunity term C; two prefixes plus critic/prefill/walltime/unknown usage are not free. Short128 versus whole2048 may lower cost, but neither C nor empirical success variance is measured yet.',
        present_method_scope='No certificate for current R33/R35 binary pairjudge, no stationarity after a single MH step, no current actualagent Q/critic calibration claim, and no hidden official reward online.',
        R34_semantics='Large token-distribution shifts among generic reasoning openings and formatting do not prove strategy or success differences.',
        API_VM_GPU_download_fit_actor_calls=0)
    path=root/'artifacts/prefix_committor_MH_independent_math_review_round36_20261012.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(artifact=str(path),passed=True,exact_cases=len(checks),toy=toy)))


if __name__=='__main__':main()
