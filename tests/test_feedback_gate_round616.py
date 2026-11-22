from power_agent.feedback_gate_round616 import AutomationGate


CONFIG=dict(window=2,repeats=2,delta=.45,presence=.5,precision=.4,
            errors=True,loops=True,adaptive=True,thought_presence_anchor=.3,
            single_call_recovery532=True,search_streak=3)


def messages(outputs,name='api_call'):
    result=[dict(role='user',content='test')]
    for i,output in enumerate(outputs):
        result.extend([dict(role='assistant',tool_calls=[dict(id=str(i),function=dict(name=name,arguments='{}'))]),
                       dict(role='tool',tool_call_id=str(i),content=output)])
    return result


def test_preserves_incumbent_nominal_presence_and_action():
    result=AutomationGate(CONFIG,'matched').plan([])
    assert result['thought_parameters']['presence_penalty']==.3
    assert result['action_parameters']['presence_penalty']==0
    assert result['thought_parameters']['temperature']==.6


def test_precision_retains_incumbent_coupled_repair():
    result=AutomationGate(CONFIG,'matched').plan(messages([dict(error=dict(code=422))]))
    assert result['thought_parameters']==result['action_parameters']
    assert result['action_parameters']['temperature']==.4
    assert result['action_parameters']['presence_penalty']==0


def test_logical_error_gate_and_coupled_recovery():
    agent=AutomationGate(CONFIG,'matched')
    assert not agent.plan(messages([dict(error='first')]))['state']['active']
    result=agent.plan(messages([dict(error='first'),dict(error='second')]))
    assert result['state']['active']
    assert result['thought_parameters']==result['action_parameters']
    assert result['thought_parameters']['presence_penalty']>.3


def test_guarded_search_does_not_heat_service_failures():
    result=AutomationGate(CONFIG,'search_guarded').plan(messages([dict(status_code=503)]*3,'api_search'))
    assert result['state']['infrastructure_suppressed']
    assert not result['state']['active']
    assert result['thought_parameters']['presence_penalty']==.3


def test_component_controls_remove_the_registered_channels():
    history=messages([dict(error='first'),dict(error='second')])
    assert not AutomationGate(CONFIG,'matched','no_error').plan(history)['state']['active']
    constant=AutomationGate(CONFIG,'matched','constant_intensity').plan(history)
    assert constant['thought_parameters']['temperature']==.6+CONFIG['delta']
    temperature=AutomationGate(CONFIG,'matched','temperature_only').plan(history)
    assert temperature['thought_parameters']['presence_penalty']==.3
    assert temperature['action_parameters']['presence_penalty']==0
    presence=AutomationGate(CONFIG,'matched','presence_only').plan(history)
    assert presence['thought_parameters']['temperature']==.6
    clean_search=messages([dict(result='same')]*3,'api_search')
    assert not AutomationGate(CONFIG,'matched','no_loop').plan(clean_search)['state']['active']
