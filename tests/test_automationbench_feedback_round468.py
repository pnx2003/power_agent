from power_agent.automationbench_feedback_round468 import Adapter,CONFIGS,ablation


def cycle(code,number=1):
    import json
    return [dict(role='assistant',tool_calls=[dict(id=str(number),function=dict(name='api_fetch',
        arguments='{"method":"GET","url":"/items"}'))]),
        dict(role='tool',tool_call_id=str(number),content=json.dumps(dict(error=dict(code=code,message='public error'))))]


def adapter():return Adapter(CONFIGS['auto_typed_balanced_p2468'])


def test_clean_path_is_exact_base_without_split():
    p=adapter().plan([dict(role='user',content='task')])
    assert p['thought_parameters']==p['action_parameters']
    assert p['thought_parameters']['temperature']==.6
    assert p['thought_parameters']['presence_penalty']==0
    assert not p['split']


def test_nested_schema_failure_cools_only_action():
    p=adapter().plan(cycle(422))
    assert p['thought_parameters']['temperature']==.6
    assert p['action_parameters']['temperature']==.2
    assert p['split']


def test_unconnected_account_explores_thought_without_heating_action():
    p=adapter().plan(cycle(401))
    assert p['thought_parameters']['temperature']>.6
    assert p['action_parameters']['temperature']==.6


def test_service_failure_does_not_increase_sampling_pressure():
    p=adapter().plan(cycle(503))
    assert not p['state']['active']
    assert not p['split']


def test_same_reply_retry_does_not_double_count_feedback():
    messages=cycle(401)
    p=adapter().plan(messages+messages)
    assert p['state']['public_turn']==1


def test_no_error_ablation_removes_failure_intervention():
    p=Adapter(ablation(CONFIGS['auto_typed_balanced_p2468'],'no_error')).plan(cycle(422))
    assert p['thought_parameters']==p['action_parameters']


def test_clean_progress_expires_bounded_intervention():
    messages=cycle(401)
    for i in [2,3]:
        messages.extend([dict(role='assistant',tool_calls=[dict(id=str(i),function=dict(name='api_fetch',arguments='{}'))]),
                         dict(role='tool',tool_call_id=str(i),content='{"items":['+str(i)+']}')])
    assert not adapter().plan(messages)['state']['active']
