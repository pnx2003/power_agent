"""Exact finite examples: what feedback contrast cancels and what selection needs."""
import json
import math
from pathlib import Path


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def softmax(xs):
    z = sum(math.exp(x) for x in xs)
    return [math.exp(x) / z for x in xs]


def main():
    # Normalized distributions, not arbitrary unnormalized pseudo-logprobs.
    base = dict(actual=softmax([0., 0.]), neutral=softmax([0., 0.]))
    common_style = [3., -2.]
    feedback_change = [1., -1.]
    teacher = dict(neutral=softmax(common_style),
        actual=softmax([a+b for a,b in zip(common_style, feedback_change)]))
    D = [math.log(teacher['actual'][i]/base['actual'][i]) -
         math.log(teacher['neutral'][i]/base['neutral'][i]) for i in range(2)]
    assert math.isclose(D[0] - D[1], feedback_change[0] - feedback_change[1], abs_tol=1e-12)
    # Candidate-independent normalization is irrelevant to within-state selection.
    # This example can equally represent an observation-dependent style change.
    Q = [0., 1.]
    p_first = sigmoid(D[0] - D[1])
    baseline = sum(Q) / 2
    selected = p_first*Q[0] + (1-p_first)*Q[1]
    pair_gain = .5*math.tanh((D[0]-D[1])/2)*(Q[0]-Q[1])
    assert math.isclose(selected-baseline, pair_gain, abs_tol=1e-12)
    report = dict(
        observation_independent_candidate_style_cancels_in_pair_difference=True,
        normalization='For log(RL/base)=u(x)+v(x,h)+c(h), D=u-u+v(x,h)-v(x,h0)+c(h)-c(h0). The final c is candidate independent within the same state.',
        nonzero_D_proves_useful_feedback_adaptation=False,
        feedback_dependent_style_counterexample=dict(D=D, Q=Q, selected_success=selected,
            uniform_success=baseline, gain=selected-baseline),
        exact_fixed_pair_gain='0.5*tanh(lambda*(D1-D2)/2)*(Q1-Q2)',
        iid_K2_pool_gain='E[0.5*tanh(lambda*(D1-D2)/2)*(Q1-Q2)]',
        exponential_tilt_derivative='d E_q_lambda[Q]/d lambda = Cov_q_lambda(Q,D)',
        conditions='A positive weighted alignment with downstream success Q is required; historical AUC alone does not certify live gain.',
        restart_formula_used_for_action_reranking=False,
        unmeasured='Same-state counterfactual downstream Q and cross-model transport remain unmeasured.')
    p=Path('/cpfs01/pnx/power_agent/artifacts/feedback_density_math_round39_20261012.json')
    p.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
