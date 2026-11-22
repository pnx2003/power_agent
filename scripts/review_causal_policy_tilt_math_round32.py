"""Independent CPU derivation/readback; no actor labels or model evaluation."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path


def KL(left, right):
    return sum(p * (math.log(p) - math.log(q)) for p, q in zip(left, right) if p > 0)


def main():
    root = Path('/cpfs01/pnx/power_agent')
    original = json.loads((root / 'artifacts/causal_policy_tilt_counterexample_math_round32_20261012.json').read_text())
    beta = .2
    p0 = [.5, .25, .25]; reward = [.6, 1., 0.]
    normalizer = sum(p * math.exp(r / beta) for p, r in zip(p0, reward))
    unconstrained = [p * math.exp(r / beta) / normalizer for p, r in zip(p0, reward)]
    safe = 1 / (1 + math.exp(-(.6 - .5) / beta))
    def objective(s):
        return .6 * s + .5 * (1 - s) - beta * KL([s, 1-s], [.5, .5])
    derivative = .1 - beta * math.log(safe / (1-safe))
    assert abs(derivative) < 1e-14
    assert -beta * (1 / safe + 1 / (1-safe)) < 0
    projection, chain = [], []
    for s in (0., .1, .25, .5, safe, .75, .9, 1.):
        feasible = [s, (1-s)/2, (1-s)/2]
        mean = sum(p*r for p, r in zip(feasible, reward))
        projection.append(abs(KL(feasible, unconstrained) - KL(feasible, p0) + mean/beta - math.log(normalizer)))
        chain.append(abs(KL(feasible, p0) - KL([s, 1-s], [.5, .5])))
    true_reward = .6 * safe + .5 * (1-safe)
    infeasible_success = unconstrained[1] / (unconstrained[1] + unconstrained[2])
    marginal_reward = .6 * unconstrained[0] + .5 * (1-unconstrained[0])
    assert infeasible_success > .99 and true_reward > marginal_reward
    assert abs(safe - original['causally_feasible_KL_regularized_optimal_policy'][0]) < 1e-14
    assert max(abs(a-b) for a,b in zip(unconstrained, original['unconstrained_reward_Gibbs_path_probabilities'])) < 1e-14
    assert max(projection + chain) < 1e-14
    report = dict(at=datetime.now(timezone.utc).isoformat(), passed=True,
        root_source='scripts/verify_causal_policy_tilt_round32.py', root_artifact='artifacts/causal_policy_tilt_counterexample_math_round32_20261012.json',
        independent_safe_probability=safe, optimum_derivative=derivative,
        infeasible_Gibbs_risky_success_probability=infeasible_success,
        real_environment_risky_success_probability=.5,
        optimal_real_reward=true_reward, Gibbs_marginal_real_reward=marginal_reward,
        optimal_regularized_objective=objective(safe), Gibbs_marginal_regularized_objective=objective(unconstrained[0]),
        KL_projection_max_residual=max(projection), path_policy_chain_max_residual=max(chain),
        theorem_review=dict(fixed_initial_law_and_environment_kernel_required=True,
            support='Reference must cover every considered action/path; feasible policies may change action laws only, not environment transitions.',
            path_KL_chain='KL(P_pi||P_mu)=E_Ppi sum_t log(pi(a_t|h_t)/mu(a_t|h_t)) because shared initial/environment factors cancel.',
            feasible_projection='KL(P_pi||G)=KL(P_pi||P_mu)-E_Ppi[R]/beta+logZ, so regularized optimum is the reverse-KL projection onto causally feasible path laws.',
            recursion_correct='Q*_t=r_t+E_environment V*_(t+1); V*_t=beta log E_mu exp(Q*_t/beta); pi*=mu exp((Q*-V*)/beta).',
            immediate_stochastic_rewards='If r_t depends on observation, put its expectation inside the environment expectation with V next; the published terminal-only example has zero earlier r_t.',
            optimal_future_Q_required=True,
            current_policy_Q_caveat='Unregularized terminal success under the current continuation is not generally Q*: it excludes optimal future soft value and future KL costs. It may justify a separate fixed-continuation local improvement, not this exact optimality theorem.',
            beta_convention='beta is the KL coefficient/softmax temperature; inverse tilt lambda=1/beta, not beta.',
            deterministic_special_case='Correct only for deterministic environment and fixed initial context, unrestricted full-history controls and reference support; randomness in initial states otherwise remains uncontrollable.',
            policy_RL_algorithm_claim='An actual RL trainer need not optimize the displayed objective, and a guide changes mu.'),
        stochastic_environment_issue='Unconstrained path exp(R/beta) replaces the actual conditional environment success1/2 by >.99 for risky; drawing its action marginal then executing the real environment does not restore that target.',
        API_VM_GPU_download_fit_actor_reward_label_calls=0)
    path = root / 'artifacts/causal_policy_tilt_independent_math_review_round32_20261012.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(artifact=str(path), passed=True, safe=safe, feasible_reward=true_reward, infeasible_marginal_reward=marginal_reward)))


if __name__ == '__main__': main()
