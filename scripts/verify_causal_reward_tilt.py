"""Exact finite checks of policy-constrained RL versus whole-path Gibbs tilting."""
import itertools
import json
from pathlib import Path

import numpy as np


def policies(reference, transition, rewards, terminal, beta):
    horizon = len(reference)
    value = terminal.copy()
    desirability = np.exp(beta * terminal)
    causal = np.zeros_like(reference)
    tilted_actions = np.zeros_like(reference)
    tilted_environment = np.zeros_like(transition)
    for t in range(horizon - 1, -1, -1):
        q = np.sum(transition[t] * (rewards[t] + value[None, None, :]), axis=-1)
        weights = reference[t] * np.exp(beta * q)
        causal[t] = weights / weights.sum(axis=-1, keepdims=True)
        value = np.log(weights.sum(axis=-1)) / beta
        env_weights = transition[t] * np.exp(beta * rewards[t]) * desirability[None, None, :]
        expectations = env_weights.sum(axis=-1)
        tilted_environment[t] = env_weights / expectations[..., None]
        actions = reference[t] * expectations
        tilted_actions[t] = actions / actions.sum(axis=-1, keepdims=True)
        desirability = actions.sum(axis=-1)
    return causal, tilted_actions, tilted_environment, float(value[0]), float(desirability[0])


def paths(policy, transition, rewards, terminal):
    probabilities, returns = [], []
    for choices in itertools.product(range(4), repeat=len(policy)):
        state, probability, reward = 0, 1., 0.
        for t, choice in enumerate(choices):
            action, successor = divmod(choice, 2)
            probability *= policy[t, state, action] * transition[t, state, action, successor]
            reward += rewards[t, state, action, successor]
            state = successor
        probabilities.append(probability)
        returns.append(reward + terminal[state])
    return np.array(probabilities), np.array(returns)


def kl(p, q):
    selected = p > 0
    return float(np.sum(p[selected] * np.log(p[selected] / q[selected])))


def main():
    rng = np.random.default_rng(2026101114)
    rows = []
    for deterministic in [False, True]:
        for index in range(128):
            reference = rng.uniform(.1, 1., (3, 2, 2))
            reference /= reference.sum(axis=-1, keepdims=True)
            transition = rng.uniform(.1, 1., (3, 2, 2, 2))
            transition /= transition.sum(axis=-1, keepdims=True)
            if deterministic:
                transition = np.eye(2)[rng.integers(0, 2, (3, 2, 2))]
            rewards = rng.uniform(-.3, .4, transition.shape)
            terminal = rng.uniform(0., 1., 2)
            beta = 3.
            causal, actions, tilted_env, optimum, z = policies(reference, transition, rewards, terminal, beta)
            base, reward = paths(reference, transition, rewards, terminal)
            actual, _ = paths(causal, transition, rewards, terminal)
            projected, _ = paths(actions, transition, rewards, terminal)
            joint, _ = paths(actions, tilted_env, rewards, terminal)
            gibbs = base * np.exp(beta * reward) / z
            free_energy = np.log(z) / beta
            objective = float(actual @ reward) - kl(actual, base) / beta
            rows.append(dict(deterministic=deterministic, index=index,
                causal_objective_error=abs(objective-optimum),
                gibbs_chain_error=float(np.max(abs(joint-gibbs))),
                constrained_gap_identity_error=abs(free_energy-optimum-kl(actual,gibbs)/beta),
                free_energy_minus_causal_optimum=float(free_energy-optimum),
                projected_gibbs_reward_minus_baseline=float(projected@reward-base@reward),
                causal_reward_minus_baseline=float(actual@reward-base@reward),
                causal_path_to_gibbs_kl=kl(actual,gibbs)))
    # Lottery versus a deterministic modest payoff, same fixed real environment.
    beta=10.
    safe=.2
    lottery_success=.1
    causal_safe=float(np.exp(beta*safe)/(np.exp(beta*safe)+np.exp(beta*lottery_success)))
    lottery_moment=lottery_success*np.exp(beta)+(1-lottery_success)
    gibbs_lottery=float(lottery_moment/(lottery_moment+np.exp(beta*safe)))
    example=dict(beta=beta,baseline_expected_reward=.15,
        causal_optimal_safe_probability=causal_safe,
        causal_optimal_expected_reward=causal_safe*safe+(1-causal_safe)*lottery_success,
        gibbs_projected_lottery_probability=gibbs_lottery,
        gibbs_projected_actual_expected_reward=gibbs_lottery*lottery_success+(1-gibbs_lottery)*safe,
        real_lottery_success_probability=lottery_success,
        tilted_lottery_success_probability=float(lottery_success*np.exp(beta)/lottery_moment))
    stochastic=[x for x in rows if not x['deterministic']]
    deterministic=[x for x in rows if x['deterministic']]
    passed=all(x['causal_objective_error']<1e-12 and x['gibbs_chain_error']<1e-12
               and x['constrained_gap_identity_error']<1e-12 and x['causal_reward_minus_baseline']>-1e-12 for x in rows)
    passed=passed and all(x['causal_path_to_gibbs_kl']<1e-12 for x in deterministic)
    output=dict(passed=bool(passed),cases=len(rows),paths_per_case=64,rows=rows,
        stochastic_projection_worse_than_baseline=sum(x['projected_gibbs_reward_minus_baseline']<0 for x in stochastic),
        stochastic_minimum_constraint_gap=min(x['free_energy_minus_causal_optimum'] for x in stochastic),
        deterministic_maximum_constraint_gap=max(abs(x['free_energy_minus_causal_optimum']) for x in deterministic),
        explicit_counterexample=example,
        scope='Known finite MDP arrays only. Shows the distinction between causal fixed-dynamics KL-RL and unrestricted whole-path reward tilt; no Qwen probabilities, oracle implementation or benchmark improvement claim.')
    Path('artifacts/causal_reward_tilt_math_20261011.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k!='rows'}))
    assert passed


if __name__ == '__main__':
    main()
