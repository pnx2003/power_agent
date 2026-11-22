"""Finite checks of MH integrability and a cyclic preference counterexample.

The algebraic proof is in the adjacent research note. These numerical checks
are examples, not a substitute for the proof or an agent performance claim.
"""
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/cpfs01/pnx/power_agent')


def kernel(p, scores):
    n = len(p)
    matrix = [[0.0] * n for _ in p]
    for i in range(n):
        for j in range(n):
            if i != j:
                matrix[i][j] = p[j] * min(1.0, math.exp(scores[i][j]))
        matrix[i][i] = 1.0 - sum(matrix[i])
    return matrix


def cycle_residual(scores):
    return max(abs(scores[i][j] + scores[j][k] + scores[k][i])
               for i in range(len(scores)) for j in range(len(scores))
               for k in range(len(scores)))


def main():
    rng = random.Random(2026101991)
    worst_balance = worst_cycle = worst_rowsum = 0.0
    for _ in range(128):
        n = rng.randrange(2, 9)
        unnormalized = [rng.uniform(0.1, 1.0) for _ in range(n)]
        p = [x / sum(unnormalized) for x in unnormalized]
        phi = [rng.uniform(-3.0, 3.0) for _ in p]
        scores = [[phi[j] - phi[i] for j in range(n)] for i in range(n)]
        weights = [p[i] * math.exp(phi[i]) for i in range(n)]
        pi = [x / sum(weights) for x in weights]
        matrix = kernel(p, scores)
        worst_balance = max(worst_balance, max(
            abs(pi[i] * matrix[i][j] - pi[j] * matrix[j][i])
            for i in range(n) for j in range(n)))
        worst_cycle = max(worst_cycle, cycle_residual(scores))
        worst_rowsum = max(worst_rowsum, max(abs(sum(row) - 1) for row in matrix))
    # Rock-paper-scissors: antisymmetric, but no consistent scalar potential.
    p = [1 / 3] * 3
    a = math.log(3)
    scores = [[0, a, -a], [-a, 0, a], [a, -a, 0]]
    matrix = kernel(p, scores)
    pi = p
    q = [0, 0.5, 1]
    next_pi = [sum(pi[i] * matrix[i][j] for i in range(3)) for j in range(3)]
    circulation = pi[0] * matrix[0][1] - pi[1] * matrix[1][0]
    old_reward = sum(x * y for x, y in zip(p, q))
    new_reward = sum(x * y for x, y in zip(next_pi, q))
    passed = (worst_balance < 1e-12 and worst_cycle < 1e-12
              and worst_rowsum < 1e-12 and cycle_residual(scores) > 1
              and max(abs(x-y) for x,y in zip(pi,next_pi)) < 1e-12
              and abs(circulation - 2/27) < 1e-12
              and abs(old_reward-new_reward) < 1e-12)
    report = dict(at=datetime.now(timezone.utc).isoformat(), passed=passed,
        potential_cases=128, max_detailed_balance_residual=worst_balance,
        max_cycle_residual=worst_cycle, max_row_sum_residual=worst_rowsum,
        cyclic_counterexample=dict(reference=p, scores=scores, kernel=matrix,
            stationary=pi, one_step=next_pi, triangle_sum=3*a,
            directed_stationary_current=circulation, continuation_success=q,
            before_success=old_reward, after_success=new_reward),
        scope='Fixed finite paid candidate pool, positive independent proposal p, deterministic scores. No gain/cost/agent deployment claim.',
        actor_calls=0, model_calls=0, VM_calls=0)
    out=ROOT/'artifacts/round25_pairwise_potential_verification_20261012.json'
    out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('passed','potential_cases','max_detailed_balance_residual','actor_calls')}))
    if not passed:
        raise AssertionError('Finite MH integrability examples failed')


if __name__ == '__main__':
    main()
