"""Finite-state checks of an experience target, proposal mixing, and local Z."""

from datetime import datetime, timezone
import itertools
import json
import math
from pathlib import Path

from power_agent.experience_power_kernel import (
    ExperienceNeighbor, experience_log_mh_ratio, logsumexp,
    memory_advantages, tilted_logprobs, tilt_kl_bound,
)


STATES = list(itertools.product((0, 1), repeat=2))


def probs(log_values):
    normalizer = logsumexp(log_values)
    return [math.exp(v-normalizer) for v in log_values]


def transition_matrix(base, proposal, score, alpha, beta, use_experience_term=True):
    target = probs([alpha*math.log(p)+beta*f for p, f in zip(base, score)])
    laws = [[.25, .75] if x[-1] == 0 else [.6, .4] for x in STATES]
    matrix = [[0.]*4 for _ in STATES]
    for i, x in enumerate(STATES):
        for cut in (0, 1):
            prefix_mass = math.fsum(p for y, p in zip(STATES, proposal) if y[:cut] == x[:cut])
            for j, y in enumerate(STATES):
                if x[:cut] != y[:cut]:
                    continue
                qx, qy = proposal[i]/prefix_mass, proposal[j]/prefix_mass
                ratio = experience_log_mh_ratio(alpha, beta if use_experience_term else 0,
                    math.log(base[i]), math.log(base[j]), math.log(qx), math.log(qy),
                    laws[i][cut], laws[j][cut], score[i], score[j])
                acceptance = math.exp(min(0., ratio))
                mass = laws[i][cut]*qy
                matrix[i][j] += mass*acceptance
                matrix[i][i] += mass*(1-acceptance)
    balance = max(abs(target[i]*matrix[i][j]-target[j]*matrix[j][i])
                  for i in range(4) for j in range(4))
    stationarity = max(abs(sum(target[i]*matrix[i][j] for i in range(4))-target[j]) for j in range(4))
    assert all(abs(sum(row)-1) < 1e-14 for row in matrix)
    return dict(target=target, matrix=matrix, detailed_balance_error=balance,
                stationarity_error=stationarity)


def two_state_success(target_success, proposal_success, attempts, initial_success=0.):
    into_correct = proposal_success*min(1., target_success*(1-proposal_success)
                                        /((1-target_success)*proposal_success))
    into_wrong = (1-proposal_success)*min(1., (1-target_success)*proposal_success
                                          /(target_success*(1-proposal_success)))
    success = initial_success
    for _ in range(attempts):
        success = (1-success)*into_correct+success*(1-into_wrong)
    return success


def verify():
    p, q = [.56, .14, .06, .24], [.24, .06, .595, .105]
    score = [-.2, 0., 1., -.3]
    kernel = transition_matrix(p, q, score, 2., 3.)
    assert kernel['detailed_balance_error'] < 1e-14 and kernel['stationarity_error'] < 1e-14
    missing_term = transition_matrix(p, q, score, 2., 3., False)
    assert missing_term['stationarity_error'] > .01

    # State-local baselines cancel in a local normalized softmax update.
    logp, values = [math.log(.7), math.log(.3)], [.1, .9]
    direct = tilted_logprobs(logp, values, 3.)
    centered = tilted_logprobs(logp, [v-.6 for v in values], 3.)
    assert max(abs(x-y) for x, y in zip(direct, centered)) < 1e-14
    kl = sum(math.exp(a)*(a-b) for a, b in zip(direct, logp))
    bound = tilt_kl_bound(3., max(values)-min(values))
    assert kl <= bound
    all_success = memory_advantages([ExperienceNeighbor('inspect', 1.),
                                    ExperienceNeighbor('patch', 1.)], ['inspect', 'patch', 'novel'])
    assert all(a == 0. for a in all_success['advantages'].values())

    # Local JitRL products include history-dependent partition functions.
    # They are generally different from one global exp(beta*sum A) tilt.
    base = [.25]*4
    local = [.25, .25, .5/(1+math.exp(2)), .5*math.exp(2)/(1+math.exp(2))]
    global_tilt = probs([math.log(x)+a for x, a in zip(base, [0., 0., 0., 2.])])
    assert max(abs(x-y) for x, y in zip(local, global_tilt)) > .1

    power_success = .2**2/(.8**2+.2**2)
    beta = 5.
    experience_success = probs([2*math.log(.8), 2*math.log(.2)+beta])[1]
    finite = dict(start='wrong', mh_proposals=2,
                  unchanged_power_target=power_success,
                  tilted_target=experience_success,
                  unchanged_proposal_correct=power_success,
                  guided_proposal_correct=.6,
                  target_only_success=two_state_success(experience_success, power_success, 2),
                  proposal_only_success=two_state_success(power_success, .6, 2),
                  target_and_proposal_success=two_state_success(experience_success, .6, 2),
                  perfect_selection_upper_bound_with_old_proposal=1-(1-power_success)**2,
                  base_pass4=1-.8**4,
                  scope='Constructed two-outcome model, not an Agent performance prediction')
    assert finite['target_only_success'] < finite['base_pass4'] < finite['target_and_proposal_success']
    assert finite['target_only_success'] <= finite['perfect_selection_upper_bound_with_old_proposal']+1e-14
    result = dict(at=datetime.now(timezone.utc).isoformat(),
        experience_target_kernel=kernel,
        omitted_experience_term_stationarity_error=missing_term['stationarity_error'],
        all_success_memory=all_success,
        local_vs_global_normalization=dict(local_policy_path_probs=local,
                                           global_energy_path_probs=global_tilt),
        kl_check=dict(actual=kl, bound=bound, relative_to='supplied prior'),
        finite_budget_example=finite,
        production_sampler_changed=False,
        scope='Finite identities and counterexamples; no benchmark or true-advantage guarantee')
    return result


if __name__ == '__main__':
    result = verify()
    Path('artifacts/jitrl_power_math_checks_20261005.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='experience_target_kernel'}, indent=2))
