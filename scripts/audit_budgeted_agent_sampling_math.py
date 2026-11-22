"""Finite, dependency-free checks for the proposed agent sampling design.

This is a mathematical experiment, not an AgentBay runner or a task evaluator.
Run: python scripts/audit_budgeted_agent_sampling_math.py
"""

import itertools
import json
import math


def normalize(values):
    total = sum(values)
    return [value / total for value in values]


def phase_weight_check():
    # Reasoning token, environment observation, action token; variable-length
    # leaves include an ordinary EOS probability followed by absorbing EOS.
    reasoning = (0.7, 0.3)
    environment = ((0.8, 0.2), (0.4, 0.6))
    actions = (((0.9, 0.1), (0.3, 0.7)), ((0.55, 0.45), (0.2, 0.8)))
    alpha_r, alpha_a, beta = 1.0, 1.2, 0.7
    target, recovered = [], []
    errors = []
    for r, o, a in itertools.product(range(2), repeat=3):
        pr, pe, pa = reasoning[r], environment[r][o], actions[r][o][a]
        qr = normalize([v**alpha_r for v in reasoning])[r]
        qa = normalize([v**alpha_a for v in actions[r][o]])[a]
        # Toy visible progress, not labels from a real benchmark.
        v0, v1, v2 = 0.0, 0.1 * r, 0.5 * (o == a)
        for ended_early in (False, True):
            # The late branch emits a token of mass .6 then deterministic EOS;
            # the early branch emits EOS of mass .4 immediately.
            p_end = 0.4 if ended_early else 0.6
            q_end = normalize([0.4**alpha_a, 0.6**alpha_a])[
                0 if ended_early else 1
            ]
            logw = alpha_r * math.log(pr) - math.log(qr) + beta * (v1 - v0)
            logw += alpha_a * math.log(pa) - math.log(qa) + beta * (v2 - v1)
            logw += alpha_a * math.log(p_end) - math.log(q_end)
            # Observations come from the same environment transition law in
            # target and proposal; pe must NOT be raised to alpha_a.
            direct = pe * pr**alpha_r * pa**alpha_a * p_end**alpha_a * math.exp(beta * v2)
            weighted = qr * pe * qa * q_end * math.exp(logw)
            target.append(direct)
            recovered.append(weighted)
            errors.append(abs(direct - weighted))
    tv = sum(abs(x - y) for x, y in zip(normalize(target), normalize(recovered))) / 2
    assert max(errors) < 1e-12 and tv < 1e-12
    return {"leaves": len(target), "max_mass_error": max(errors), "total_variation": tv}


def auxiliary_resampling_check():
    weights = (0.8, 0.15, 0.05)
    future_values = (0.4, 0.9, 0.6)
    eps = 0.2
    guided = normalize([w * math.exp(v) for w, v in zip(weights, future_values)])
    ancestors = [(1 - eps) * v + eps / len(weights) for v in guided]
    corrections = [w / r for w, r in zip(weights, ancestors)]
    # E_r[(W_A/r_A) f(A)] = sum_i W_i f(i), prior to self-normalization.
    f = (1.0, -2.0, 4.0)
    expected = sum(r * c * v for r, c, v in zip(ancestors, corrections, f))
    desired = sum(w * v for w, v in zip(weights, f))
    assert abs(expected - desired) < 1e-12
    return {"expected_weighted_statistic": expected, "target_statistic": desired}


def covariance_check():
    p = (0.6, 0.3, 0.1)
    alpha = 1.2
    rows = []
    for reward in ((1, 0, 0), (0, 0, 1)):
        w = normalize([v**alpha for v in p])
        mean_r = sum(a * r for a, r in zip(w, reward))
        mean_l = sum(a * math.log(v) for a, v in zip(w, p))
        covariance = sum(a * r * math.log(v) for a, r, v in zip(w, reward, p)) - mean_r * mean_l
        def objective(exponent):
            return sum(a * r for a, r in zip(normalize([v**exponent for v in p]), reward))
        finite_difference = (objective(alpha + 1e-5) - objective(alpha - 1e-5)) / 2e-5
        assert abs(covariance - finite_difference) < 1e-9
        rows.append({"covariance": covariance, "finite_difference": finite_difference})
    return rows


def pass4_example():
    # Four decisions, each succeeds with p=.6. An error is irreversible in this
    # toy problem. Four IID full trajectories cost 16 action samples.
    p, depth = 0.6, 4
    iid_pass4 = 1 - (1 - p**depth)**4
    # Two candidates at each decision cost 8 action samples (judge cost excluded).
    # On a mixed pair, c is the probability of selecting its correct candidate.
    def adaptive(c):
        per_step = p * p + 2 * p * (1 - p) * c
        return per_step**depth
    threshold = (iid_pass4 ** (1 / depth) - p * p) / (2 * p * (1 - p))
    return {
        "single_pass": p**depth, "iid_pass4": iid_pass4,
        "two_candidates_per_step_perfect_feedback": adaptive(1.0),
        "two_candidates_per_step_80pct_mixed_pair_selection": adaptive(0.8),
        "required_mixed_pair_selection_accuracy": threshold,
        "iid_action_samples": 16, "adaptive_action_samples": 8,
        "warning": "Toy feasibility and selector requirement, not a benchmark prediction; judge cost excluded.",
    }


def main():
    # 40*2048 tokens; four MH proposals at every expanding horizon, with cut
    # uniform over integer positions [0, current_length-1].
    block, stages, moves = 2048, 40, 4
    length = block * stages
    generation = length + moves * sum((block * k + 1) / 2 for k in range(1, stages + 1))
    correct_paths, wrong_path = [0.06] * 10, 0.4
    joint_power_success = sum(v * v for v in correct_paths) / (sum(v * v for v in correct_paths) + wrong_path**2)
    print(json.dumps({
        "phase_and_environment_weight_identity": phase_weight_check(),
        "auxiliary_selection_importance_identity": auxiliary_resampling_check(),
        "power_reward_derivative": covariance_check(),
        "uniform_mh_generation_only": {"retained_tokens": length, "expected_generated_tokens": generation, "multiple": generation / length},
        "reasoning_multiplicity_counterexample": {"base_correct_action_mass": 0.6, "joint_alpha2_correct_mass": joint_power_success, "marginal_action_alpha2_correct_mass": 0.6**2 / (0.6**2 + 0.4**2)},
        "beyond_iid_pass4_toy": pass4_example(),
    }, indent=2))


if __name__ == "__main__":
    main()
