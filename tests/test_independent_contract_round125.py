from scripts.validate_independent_contract_round125 import (
    ground_audit,
    parse_object,
    select_candidate,
    validate_contract,
)


CONTRACT = {'requirements': [dict(id='R1', requirement='write the requested value',
    source_quote='value must be 63', public_check='read the produced value')]}
STEPS = [dict(step=1, commands=[dict(keystrokes="printf '64' > result.txt\n")],
              observed_output=['']),
         dict(step=2, commands=[dict(keystrokes='cat result.txt\n')], observed_output=['64'])]


def audit(status, step, source, quote):
    return {'checks': [dict(requirement_id='R1', status=status, reason='check the value',
                           evidence=[dict(step=step, source=source, quote=quote)])]}


def test_task_contract_requires_an_actual_instruction_quote():
    assert validate_contract(CONTRACT, 'The value must be 63.')
    assert not validate_contract(CONTRACT, 'Choose any reasonable value.')
    assert validate_contract(CONTRACT, 'Choose any reasonable value.', require_exact_quotes=False)


def test_unclosed_reasoning_is_not_a_verdict():
    assert parse_object('<think>{"checks": []}') is None
    assert parse_object('analysis</think>```json\n{"checks": []}\n```') == {'checks': []}
    assert parse_object('{"checks": []}', thinking=False) == {'checks': []}


def test_attempted_command_cannot_certify_completion():
    value = audit('met', 1, 'commands', "printf '64' > result.txt")
    result = ground_audit(value, CONTRACT, STEPS)
    assert result['verdict'] == 'unresolved'
    assert result['checks'][0]['status'] == 'unknown'


def test_concrete_semantic_failure_can_be_grounded():
    result = ground_audit(audit('violated', 2, 'observed_output', '64'), CONTRACT, STEPS)
    assert result['verdict'] == 'contradicted'
    assert result['checks'][0]['evidence'][0]['step'] == 2


def test_fabricated_or_wrong_source_quote_cannot_certify_completion():
    for step, source, quote in [(2, 'observed_output', '63'), (1, 'observed_output', 'printf')]:
        result = ground_audit(audit('met', step, source, quote), CONTRACT, STEPS)
        assert result['verdict'] == 'unresolved'


def test_missing_requirement_prevents_full_support():
    contract = {'requirements': CONTRACT['requirements'] + [dict(id='R2')]}
    result = ground_audit(audit('met', 2, 'observed_output', '64'), contract, STEPS)
    assert result['verdict'] == 'unresolved'
    assert result['checks'][1]['status'] == 'unknown'


def test_selection_requires_positive_evidence_and_contradicted_base():
    for status in ['unresolved', 'contradicted']:
        assert select_candidate('base', 'other', {
            'base': {'verdict': 'contradicted'}, 'other': {'verdict': status}}) == 'base'
    assert select_candidate('base', 'other', {
        'base': {'verdict': 'contradicted'}, 'other': {'verdict': 'supported'}}) == 'other'
    assert select_candidate('base', 'other', {
        'base': {'verdict': 'supported'}, 'other': {'verdict': 'supported'}}) == 'base'
