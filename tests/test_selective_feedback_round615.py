from dataclasses import replace
import json

from power_agent.progress_sampling_round355 import ProgressController
from power_agent.selective_feedback_round615 import Automation, controller_class


def controller():
    value=controller_class(ProgressController,dict(thought_anchor=.6))('typed_adaptive_stall')
    value.recipe=replace(value.recipe,window=1)
    return value


def test_recovery_needs_persistent_error_and_expires():
    value=controller()
    assert not value.observe(True,['test a'],'AssertionError: first')['active']
    assert value.observe(True,['test b'],'AssertionError: second')['active']
    assert value.parameters(True)[0]['temperature']>.6
    assert not value.observe(False,['test c'],'passed')['active']
    assert value.parameters(True)[0]['presence_penalty']==0


def test_precision_repairs_action_immediately():
    value=controller()
    assert value.observe(True,['compile'],'SyntaxError: broken')['active']
    assert value.parameters(False)[0]['temperature']==.4
    assert value.parameters(True)[0]['temperature']==.6


def test_loop_requires_consecutive_identical_action_and_output():
    value=controller()
    assert not value.observe(False,['search a'],'unchanged')['active']
    assert not value.observe(False,['search b'],'unchanged')['active']
    assert value.observe(False,['search b'],'unchanged')['selective_loop_trigger']
    value=controller()
    value.recipe=replace(value.recipe,loops=False)
    value.observe(False,['search'],'unchanged')
    assert not value.observe(False,['search'],'unchanged')['active']


def conversation(outputs):
    messages=[dict(role='user',content='test')]
    for i,output in enumerate(outputs):
        messages.extend([dict(role='assistant',tool_calls=[dict(id=str(i),function=dict(name='search',arguments='{}'))]),
                         dict(role='tool',tool_call_id=str(i),content=json.dumps(output))])
    return messages


def test_service_errors_do_not_trigger_exploration_or_loop():
    plan=Automation(dict(window=1)).plan(conversation([dict(status_code=503,error=dict(code=503))]*2))
    assert plan['state']['infrastructure_suppressed']
    assert not plan['state']['active']
    assert plan['thought_parameters']==plan['action_parameters']


def test_component_removals_preserve_other_channels():
    messages=conversation([dict(error='task mismatch')]*2)
    config=dict(window=1)
    main=Automation(config).plan(messages)
    assert main['state']['active']
    temperature=Automation(config,'temperature_only').plan(messages)
    presence=Automation(config,'presence_only').plan(messages)
    assert temperature['thought_parameters']['temperature']==main['thought_parameters']['temperature']
    assert temperature['thought_parameters']['presence_penalty']==0
    assert presence['thought_parameters']['temperature']==.6
    assert presence['thought_parameters']['presence_penalty']==main['thought_parameters']['presence_penalty']
