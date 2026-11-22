"""Exact finite-pair check: unweighted ranking accuracy is not sufficient."""
from datetime import datetime, timezone
from fractions import Fraction
import json
import math
from pathlib import Path

ROOT = Path('/cpfs01/pnx/power_agent')


def evaluate(values, scores):
    q = Fraction(1, len(values))
    baseline = sum(q * value for value in values)
    result = 0.0
    correct = 0
    total = 0
    weighted_correct = Fraction(0)
    weighted_total = Fraction(0)
    signed_pair_gain = Fraction(0)
    for i, current in enumerate(values):
        for j, proposal in enumerate(values):
            preference = (scores[j] > scores[i]) - (scores[j] < scores[i])
            accept = min(1.0, math.exp(preference))
            result += float(q * q) * ((1 - accept) * float(current) + accept * float(proposal))
        for j in range(i + 1, len(values)):
            delta = values[j] - values[i]
            if delta == 0:
                continue
            total += 1
            right = (scores[j] > scores[i]) == (delta > 0)
            correct += right
            gap = abs(delta)
            weighted_total += gap
            weighted_correct += gap if right else 0
            signed_pair_gain += q * q * gap * (1 if right else -1)
    exact_pair_identity = (1 - math.exp(-1)) * float(signed_pair_gain)
    assert abs(result - float(baseline) - exact_pair_identity) < 1e-12
    return dict(baseline_success=float(baseline), selected_success=result,
        actual_gain=result - float(baseline), pair_identity_gain=exact_pair_identity,
        pair_accuracy=correct / total, gap_weighted_accuracy=float(weighted_correct / weighted_total),
        values=[float(v) for v in values], scalar_scores=scores)


def main():
    values = [Fraction(0), Fraction(1, 100), Fraction(2, 100), Fraction(3, 100), Fraction(1)]
    bad = evaluate(values, [2, 3, 4, 5, 1])
    good = evaluate(values, [0, 1, 2, 3, 4])
    assert bad['pair_accuracy'] > .5 and bad['actual_gain'] < 0
    assert good['actual_gain'] > 0
    report = dict(at=datetime.now(timezone.utc).isoformat(), passed=True,
        counterexample_with_scalar_ranker=bad, perfect_ordinal_reference=good,
        actual_model_API_GPU_VM_calls=0,
        theorem='For independent X,Z~q, fixed common continuation value Q, symmetric strict binary preference J, and kappa>0: MH-style gain versus neutral Z equals (1-exp(-kappa))*sum_(i<j) q_i*q_j*abs(Q_j-Q_i)*(2*Pr(correct|i,j)-1).',
        assumptions=['The real continuation resource law is fixed and common; extra-budget opportunity cost excluded.',
            'Prefix samples are independent from the same q; preference is symmetric under label swaps.',
            'No ties for the evaluated distinct Q values; all pairs retained.'],
        implication='Even a scalar ranker with unweighted AUC .6 can reduce success. Training/teacher AUC alone cannot certify current-actor gain.',
        scope='Finite mathematical example and identity check, not evidence about current judge accuracy or current benchmark outcomes.')
    path = ROOT / 'artifacts/pair_criterion_weighted_gain_math_round37_20261012.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
