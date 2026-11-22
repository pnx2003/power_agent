"""Population pair ranking identifies true verified-label odds, not path RL."""
import json
import math
from pathlib import Path


def sigmoid(x):
    return 1/(1+math.exp(-x))


def main():
    prior = [.2, .5, .3]
    value = [.15, .4, .8]
    mean = sum(p*q for p, q in zip(prior, value))
    positive = [p*q/mean for p, q in zip(prior, value)]
    negative = [p*(1-q)/(1-mean) for p, q in zip(prior, value)]
    scores = [math.log(p/n) for p, n in zip(positive, negative)]
    errors = []
    for q, score in zip(value, scores):
        errors.append(abs(score-(math.log(q/(1-q))-math.log(mean/(1-mean)))))
    gradient = [0.] * len(prior)
    selected_mean = 0.
    pair_gains = []
    orientation_errors = []
    for i in range(len(prior)):
        for j in range(len(prior)):
            mass = positive[i]*negative[j]
            derivative = -mass*sigmoid(scores[j]-scores[i])
            gradient[i] += derivative
            gradient[j] -= derivative
            posterior = positive[i]*negative[j]/(positive[i]*negative[j]+positive[j]*negative[i])
            orientation_errors.append(abs(posterior-sigmoid(scores[i]-scores[j])))
            choose_j = sigmoid(scores[j]-scores[i])
            chosen = (1-choose_j)*value[i]+choose_j*value[j]
            gain = (choose_j-.5)*(value[j]-value[i])
            pair_gains.append(gain)
            selected_mean += prior[i]*prior[j]*chosen
    assert max(errors) < 1e-14 and max(orientation_errors) < 1e-14
    assert max(abs(x) for x in gradient) < 1e-14
    assert min(pair_gains) >= 0 and selected_mean >= mean
    # A separately paid head/clock intervention can outweigh a correct rank.
    cost_opportunity = .2
    report = dict(passed=True, model_calls=0, VM_calls=0,
                  class_odds_identity_max_error=max(errors), pair_orientation_error=max(orientation_errors),
                  unrestricted_pair_population_gradient_max_abs=max(abs(x) for x in gradient),
                  reference_success=mean, oracle_same_resource_pair_success=selected_mean,
                  oracle_pair_gain=selected_mean-mean,
                  hypothetical_full_budget_opportunity_cost=cost_opportunity,
                  net_full_budget_gain=selected_mean-mean-cost_opportunity,
                  source_estimand='logit Pr_teacher(Y=1 | prefix, task, phase, S=verified_completed) up to a group constant',
                  no_absolute_success_calibration=True, no_current_policy_transport_certificate=True,
                  no_global_RL_path_distribution_equivalence=True,
                  finite_data_regularization_and_feature_error_not_certified=True,
                  source_ratio='f_positive(x)/f_negative(x)=Q_S(x)/(1-Q_S(x)) * (1-m_S)/m_S',
                  scope='Known finite population algebra; its conditional gain does not prove learned source ranks or fair benchmark improvement.')
    destination = Path(__file__).resolve().parents[1]/'artifacts/true_reward_pair_odds_math_round30_20261012.json'
    destination.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
