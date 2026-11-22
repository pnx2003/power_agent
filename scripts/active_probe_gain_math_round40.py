"""Decision value, predictive accuracy, and probe discrimination are distinct."""
import json
import math
from pathlib import Path


def evaluate(p, eta1, eta2, Q, cost):
    a1 = p*Q[0][0] + (1-p)*Q[0][1]
    a2 = p*Q[1][0] + (1-p)*Q[1][1]
    probe = p*(eta1*Q[0][0] + (1-eta1)*Q[1][0]) + (1-p)*(eta2*Q[0][1] + (1-eta2)*Q[1][1]) - cost
    uniform = (a1+a2)/2
    formula = p*(eta1-.5)*(Q[0][0]-Q[1][0]) + (1-p)*(eta2-.5)*(Q[0][1]-Q[1][1]) - cost
    assert math.isclose(probe-uniform, formula, abs_tol=1e-12)
    return dict(p=p, eta1=eta1, eta2=eta2, Q=Q, cost=cost,
        probe_value=probe, uniform_value=uniform, best_prior_value=max(a1,a2),
        gain_vs_uniform=probe-uniform, gain_vs_best_prior=probe-max(a1,a2))


def main():
    examples = [evaluate(.99,.6,.4,[[1,0],[0,1]],0),
        evaluate(.99,1,0,[[1,0],[0,1]],.001),
        evaluate(.5,.5,.5,[[1,0],[0,1]],0),
        evaluate(.5,1,0,[[1,1],[0,0]],.01)]
    assert examples[0]['gain_vs_best_prior'] < 0
    assert examples[1]['gain_vs_best_prior'] > 0
    assert examples[2]['gain_vs_best_prior'] == 0
    assert examples[3]['gain_vs_best_prior'] < 0
    report = dict(examples=examples,
        gain_vs_uniform='p*(eta1-.5)*(Q11-Q21)+(1-p)*(eta2-.5)*(Q12-Q22)-c',
        gain_vs_best_prior='V_probe - max_i E_theta[Q_i(theta)]',
        general_VOI='E_o[max_i E_theta_given_o Q_i(theta)] - max_i E_theta Q_i(theta) - c',
        scope='Known finite-state illustrative matrices only. Real actor beliefs and counterfactual downstream success are not assumed known.',
        corrected_Opus_claims=[
            'The displayed difference formula is relative to uniform selection, not the best prior action.',
            'p near .5 is not necessary for a beneficial probe; an excellent cheap probe can help even at p=.99.',
            'Correct output prediction is not sufficient for discrimination: a constant-output command can be perfectly predicted in both states and supply no decision information.',
            'Even perfect state discrimination cannot help if the same candidate dominates in both states.',
            'Six synthetic situations cannot estimate a general calibrated eta or establish Terminal-Bench performance.'])
    p=Path('/cpfs01/pnx/power_agent/artifacts/active_probe_gain_math_round40_20261012.json')
    p.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
