import asyncio
from dataclasses import asdict
import json
from unittest.mock import patch

import pytest

from power_agent.clawarena_progress_round371 import ClawProgress
from power_agent.progress_sampling_round355 import RECIPES


def messages(output,call_id='one',root='Solve the task.'):
    return [dict(role='user',content=root),dict(role='assistant',content=None,
        tool_calls=[dict(id=call_id,function=dict(name='RunSubagent',arguments=dict(id='worker')))]),
        dict(role='tool',tool_call_id=call_id,content=output)]


def test_compiler_error_uses_same_precision_repair_as_terminal_controller():
    adapter=ClawProgress(asdict(RECIPES['typed_adaptive_stall']))
    plan=adapter.plan(messages('main.c:7: error: expected semicolon'))
    assert plan['state']['detected_error_kind']=='precision'
    assert plan['thought_parameters']['temperature']==1.
    assert plan['action_parameters']['temperature']==.8
    assert plan['action_parameters']['presence_penalty']==.25 and plan['split']
    json.dumps(plan)


def test_retry_does_not_consume_a_cycle_but_a_new_repeated_action_escalates():
    adapter=ClawProgress(asdict(RECIPES['typed_adaptive_stall']))
    first=adapter.plan(messages('main.c:7: error: expected semicolon'))
    replay=adapter.plan(messages('main.c:7: error: expected semicolon'))
    assert not replay['observed_new_public_cycle'] and replay['state']==first['state']
    repeated=adapter.plan(messages('main.c:7: error: expected semicolon',call_id='two'))
    assert repeated['state']['active_error_kind']=='loop'
    assert repeated['thought_parameters']['temperature']>1.
    assert repeated['action_parameters']['temperature']==1.


def test_official_round_grade_and_prior_tool_errors_do_not_trigger_recovery():
    adapter=ClawProgress(asdict(RECIPES['typed_adaptive_stall']))
    plan=adapter.plan([dict(role='user',content='Solve the task.'),
        dict(role='assistant',content='Done.'),
        dict(role='user',content='Incorrect. AssertionError: failed official check.')])
    assert not plan['state']['active'] and not plan['observed_new_public_cycle']
    prior=messages('Error: failure')+[dict(role='assistant',content='Fixed.'),dict(role='user',content='Next question.')]
    plan=adapter.plan(prior)
    assert not plan['state']['active']


def test_background_tool_notifications_are_public_and_preflight_state_is_separate():
    adapter=ClawProgress(asdict(RECIPES['cool_anchor_typed']))
    first=adapter.plan([dict(role='user',content='Use Read for /workspace/check.txt.'),
        dict(role='assistant',content='Read.'),dict(role='user',content=
             '<task-notification>Background subagent FAILED. Error: tool failed</task-notification>')])
    assert first['state']['active'] and first['thought_parameters']['temperature']>1.
    task=adapter.plan([dict(role='user',content='Solve the real benchmark task.')])
    assert not task['state']['active']
    assert task['thought_parameters']['temperature']==.8 and not task['split']


def test_clean_tool_results_decay_recovery_and_restore_the_static_anchor():
    adapter=ClawProgress(asdict(RECIPES['cool_anchor_typed']))
    adapter.plan(messages('Error: failed'))
    adapter.plan(messages('new result',call_id='two'))
    final=adapter.plan(messages('different result',call_id='three'))
    assert not final['state']['active']
    assert final['thought_parameters']['temperature']==.8 and not final['split']
