"""A finite stochastic-environment counterexample to unconstrained path tilting."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path


def kl(p, q):
    return sum(x * math.log(x / y) for x, y in zip(p, q, strict=True) if x)


def run():
    beta = .2
    base_paths = [.5, .25, .25]
    rewards = [.6, 1., 0.]
    raw = [p * math.exp(r / beta) for p, r in zip(base_paths, rewards, strict=True)]
    z = sum(raw)
    gibbs_paths = [x / z for x in raw]
    q = [.6, .5]  # Actual immutable environment expectation, not exponential moment.
    normalizer = sum(.5 * math.exp(x / beta) for x in q)
    optimal_policy = [.5 * math.exp(x / beta) / normalizer for x in q]

    def paths(safe_probability):
        return [safe_probability, (1 - safe_probability) * .5, (1 - safe_probability) * .5]

    def objective(safe_probability):
        policy = [safe_probability, 1 - safe_probability]
        return .6 * safe_probability + .5 * (1 - safe_probability) - beta * kl(policy, [.5, .5])

    pstar = paths(optimal_policy[0])
    gibbs_action_policy = [gibbs_paths[0], sum(gibbs_paths[1:])]
    grid = [i / 10000 for i in range(10001)]
    grid_best = max(grid, key=objective)
    projection_residuals = []
    chain_residuals = []
    for safe in grid:
        actual = paths(safe)
        expected_reward = sum(p * r for p, r in zip(actual, rewards, strict=True))
        projection_residuals.append(abs(kl(actual, gibbs_paths) - (kl(actual, base_paths) - expected_reward / beta + math.log(z))))
        chain_residuals.append(abs(kl(actual, base_paths) - kl([safe, 1-safe], [.5, .5])))
    report = dict(at=datetime.now(timezone.utc).isoformat(), passed=True,
        beta=beta, paths=['safe deterministic reward .6', 'risky success reward1', 'risky failure reward0'],
        immutable_environment_risky_success_probability=.5, base_policy=[.5, .5],
        base_path_probabilities=base_paths, unconstrained_reward_Gibbs_path_probabilities=gibbs_paths,
        unconstrained_Gibbs_risky_success_probability=gibbs_paths[1]/sum(gibbs_paths[1:]),
        causally_feasible_KL_regularized_optimal_policy=optimal_policy,
        feasible_optimal_path_probabilities=pstar, Gibbs_action_marginal_policy=gibbs_action_policy,
        objective_optimal=objective(optimal_policy[0]), objective_Gibbs_marginal_executed_in_real_environment=objective(gibbs_action_policy[0]),
        optimal_expected_reward=.6*optimal_policy[0]+.5*optimal_policy[1],
        Gibbs_marginal_real_environment_expected_reward=.6*gibbs_action_policy[0]+.5*gibbs_action_policy[1],
        grid_best_safe_probability=grid_best, grid_optimum_distance=abs(grid_best-optimal_policy[0]),
        KL_projection_identity_max_residual=max(projection_residuals),
        same_environment_path_KL_chain_identity_max_residual=max(chain_residuals),
        conditional_theorem=dict(assumptions='Finite horizon, fixed initial state, same uncontrollable environment kernel, full observable history including resources, reference action support, exact expectations, terminal payoff; actual RL algorithm need not solve this objective.',
            objective='J(pi)=E_pi[R]-beta KL(P_pi || P_reference)',
            terminal='V_T(history)=terminal payoff',
            recursion='Q_t(h,a)=r_t(h,a)+E_environment[V_(t+1)(h,a,o)]; V_t(h)=beta log sum_a pi_reference(a|h) exp(Q_t(h,a)/beta)',
            optimum='pi_star(a|h)=pi_reference(a|h) exp((Q_t(h,a)-V_t(h))/beta)',
            critic_requirement='This Q_star includes the optimal future soft value and future KL penalties. The success probability Q_mu under a fixed current guided continuation is a different quantity; its tilt can support local policy improvement but does not reproduce the globally optimal regularized RL policy.',
            sampling='A valid same-prefix MH kernel with scalar potential Q/beta targets the conditional optimum if allowed to mix; finite proposals/deadlines/domain restrictions change that guarantee.',
            path_projection='P_pi_star is the feasible-family minimizer of KL(P_pi || normalized P_reference exp(R/beta)). Unconstrained path Gibbs can change environment outcomes, so pure action control cannot generally reproduce it.',
            deterministic_special_case='For deterministic environment and fixed initial context, unrestricted full-history policies can represent the path Gibbs target.',
            guide_scope='Adding an experience guide changes the reference policy; teacher RL ratios then do not automatically target the guided actor optimum.'),
        implications=['For local action improvement, estimate acting then continuing under the current policy and remaining resources. For exact regularized-optimum emulation, the stronger soft Bellman Q_star is required. Raw outcome-conditioned path frequencies do not supply either certificate.',
            'A pair-dependent judge lacks a global scalar-Q certificate; evaluate its actual fair-budget decisions.',
            'Same-context checkpoint density changes identify policy changes, not the feasible optimal value function or actual training objective.'],
        primary_sources=['https://www.cs.cmu.edu/~bziebart/publications/maximum-causal-entropy.html',
            'https://www.cs.cmu.edu/~bziebart/', 'https://arxiv.org/abs/2404.17546'],
        API_VM_GPU_download_fit_calls=0)
    assert report['unconstrained_Gibbs_risky_success_probability'] > .99
    assert report['objective_optimal'] > report['objective_Gibbs_marginal_executed_in_real_environment']
    assert max(projection_residuals) < 1e-12 and max(chain_residuals) < 1e-12
    assert report['grid_optimum_distance'] < 1e-4
    path = Path('/cpfs01/pnx/power_agent/artifacts/causal_policy_tilt_counterexample_math_round32_20261012.json')
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    run()
