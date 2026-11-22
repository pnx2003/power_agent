"""Exact rational counterexample: verified-only labels can reverse head rank."""
import json
from fractions import Fraction as F
from pathlib import Path


def main():
    rows = []
    for name, physical_success, selected_given_success, selected_given_failure in [
        ('A', F(1, 10), F(1), F(1, 81)),
        ('B', F(9, 10), F(1, 81), F(1)),
    ]:
        positive = physical_success * selected_given_success
        negative = (1-physical_success) * selected_given_failure
        selected = positive + negative
        rows.append(dict(head=name, physical_always_verifier_success=float(physical_success),
                         verified_completed_probability=float(selected),
                         verified_only_success_probability=float(positive/selected),
                         submit_required_operational_success=float(positive),
                         remaining_nonverified_physical_outcomes_unobserved=True))
    assert rows[0]['physical_always_verifier_success'] < rows[1]['physical_always_verifier_success']
    assert rows[0]['verified_only_success_probability'] > rows[1]['verified_only_success_probability']
    assert rows[0]['verified_completed_probability'] == rows[1]['verified_completed_probability']
    report = dict(passed=True, arithmetic='Exact Fraction calculations before serialization', rows=rows,
                  model_calls=0, VM_calls=0,
                  scope='Hypothetical causal selection counterexample, not estimated TMax selection parameters.',
                  verified_only_gate_does_not_identify_unconditional_Q=True,
                  operational_RL_return_must_remain_a_separate_resource_and_submit_contract=True)
    destination = Path(__file__).resolve().parents[1] / 'artifacts/verified_completion_selection_math_round29_20261012.json'
    destination.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
