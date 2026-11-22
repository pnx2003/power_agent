from dataclasses import asdict
from types import SimpleNamespace

from power_agent.progress_sampling_round355 import Recipe
from power_agent.automationbench_phase_precision_round444 import install
from scripts.monitor_automation_pilots_round444 import qualifies


def test_all_normal_replies_split_reasoning_and_precision_actions(monkeypatch):
    from power_agent import clawarena_progress_round371 as module
    monkeypatch.setattr(module, 'ProgressController', module.ProgressController)
    gateway = SimpleNamespace(JOB=dict(automation_phase_precision=dict(thought_temperature=.6),
        progress_profile=asdict(Recipe(always_split=True, feedback_mode='typed',
                                      loops=True, window=1, action_mode='base'))))
    install(gateway)
    plan = gateway.progress_adapter.plan([dict(role='user', content='Perform workflow')])
    assert plan['split']
    assert plan['thought_parameters']['temperature'] == .6
    assert plan['action_parameters']['temperature'] == .2
    assert plan['action_parameters']['presence_penalty'] == 0.
    messages = [dict(role='user', content='Perform workflow'),
        dict(role='assistant', tool_calls=[dict(id='1', function=dict(name='api_call', arguments='{}'))]),
        dict(role='tool', tool_call_id='1', content='{"error":{"code":400}}')]
    plan = gateway.progress_adapter.plan(messages)
    assert plan['action_parameters']['temperature'] == .1


def test_pilot_requires_strict_improvement_without_partial_score_regression():
    assert not qualifies(dict(candidate_passed=2, base_passed=2, candidate_mean=.5, base_mean=.4))
    assert not qualifies(dict(candidate_passed=3, base_passed=2, candidate_mean=.3, base_mean=.4))
    assert qualifies(dict(candidate_passed=3, base_passed=2, candidate_mean=.4, base_mean=.4))
