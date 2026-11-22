from dataclasses import asdict
from types import SimpleNamespace

from power_agent.automationbench_adaptation_round442 import fresh_api_error, install
from power_agent.progress_sampling_round355 import Recipe


def adapter(monkeypatch):
    from power_agent import clawarena_progress_round371 as module
    monkeypatch.setattr(module, 'ProgressController', module.ProgressController)
    profile = asdict(Recipe(feedback_mode='typed', loops=True, window=1, adaptive=True,
        action_mode='base', thought_temperature=.6, thought_presence=0.,
        action_temperature=.6, action_presence=0., precision_temperature=.4,
        precision_presence=0.))
    gateway = SimpleNamespace(JOB=dict(progress_profile=profile))
    install(gateway)
    return gateway.progress_adapter


def cycle(messages, content, ident):
    return messages + [dict(role='assistant', tool_calls=[dict(id=ident,
        function=dict(name='api_call', arguments='{"operation":"lookup"}'))]),
        dict(role='tool', tool_call_id=ident, content=content)]


def test_normal_calls_match_base_and_api_failure_only_mildly_changes_thought(monkeypatch):
    agent = adapter(monkeypatch)
    messages = [dict(role='user', content='Do the workflow')]
    initial = agent.plan(messages)
    assert initial['thought_parameters']['temperature'] == .6
    assert initial['thought_parameters']['presence_penalty'] == 0.
    assert not initial['split']
    failed = cycle(messages, '{"error":{"code":401,"message":"Not connected"}}', '1')
    plan = agent.plan(failed)
    assert plan['state']['active']
    assert .6 < plan['thought_parameters']['temperature'] <= .8
    assert plan['action_parameters']['temperature'] == .6
    assert plan['action_parameters']['presence_penalty'] == 0.
    assert plan['split']
    assert agent.plan(failed)['state']['public_turn'] == 1
    clean = agent.plan(cycle(failed, '{"ok":true}', '2'))
    assert not clean['state']['active']
    assert clean['thought_parameters']['temperature'] == .6


def test_invalid_api_arguments_cool_action_and_repeated_results_trigger_escape(monkeypatch):
    agent = adapter(monkeypatch)
    messages = [dict(role='user', content='Workflow')]
    plan = agent.plan(cycle(messages, '{"error":{"code":400,"message":"Missing recipient"}}', '1'))
    assert plan['action_parameters']['temperature'] == .4
    assert plan['thought_parameters']['temperature'] == .6
    other = [dict(role='user', content='Different workflow')]
    other = cycle(other, '{"data":[]}', '2')
    assert not agent.plan(other)['state']['active']
    other = cycle(other, '{"data":[]}', '3')
    assert agent.plan(other)['state']['repeated_action_output']
    assert agent.plan(other)['state']['active']


def test_feedback_ignores_task_text_and_old_tool_errors():
    assert not fresh_api_error([dict(role='user', content='{"error":{"code":400}}')])
    assert not fresh_api_error([dict(role='tool', content='{"error":"old"}'),
                               dict(role='assistant', content='already recovered')])
    assert fresh_api_error([dict(role='tool', content=[dict(type='text', text='{"status_code":422}')])])
