from types import SimpleNamespace

from harbor.agents.terminus_2.terminus_2 import Command
from power_agent.context_delayed_action_mh import ContextDelayedActionMH


def test_critic_distinguishes_response_plans_and_retains_the_actual_public_history():
    actor=object.__new__(ContextDelayedActionMH)
    actor._task_instruction='Write exactly 2 and inspect the result.'
    actor._action_frozen_resources=dict(returned_output_tokens_left=8000)
    actor._llm=SimpleNamespace(model_name='same-original-model')
    chat=SimpleNamespace(messages=[dict(role='user',content='Actual previous feedback')],_interleaved_thinking=False)
    state=SimpleNamespace(turns=[]);action=([Command('cat /app/answer.txt\n',.1)],False)
    response=SimpleNamespace(content='{"analysis":"inspect","plan":"test the whole contract"}',reasoning_content='private uncommitted reasoning')
    a=actor._action_value_state(state,chat,'Actual current pane',response,action)
    first=actor._value_prompt(a)
    response.content='{"analysis":"inspect","plan":"declare done immediately"}'
    b=actor._action_value_state(state,chat,'Actual current pane',response,action)
    second=actor._value_prompt(b)
    assert first!=second and 'Actual previous feedback' in first and 'Actual current pane' in first
    assert 'private uncommitted reasoning' not in first
    assert 'Neither proposed action has executed' in first
    assert 'test the whole contract' in first and 'declare done immediately' in second
    assert chat.messages==[dict(role='user',content='Actual previous feedback')]


def test_interleaved_reasoning_matches_the_message_that_would_be_committed():
    actor=object.__new__(ContextDelayedActionMH)
    response=SimpleNamespace(content='chosen JSON',reasoning_content='committed reasoning')
    chat=SimpleNamespace(messages=[],_interleaved_thinking=True)
    result=actor._action_value_state(SimpleNamespace(turns=[]),chat,'input',response,([],False))
    assert result.chosen_assistant==dict(role='assistant',content='chosen JSON',reasoning_content='committed reasoning')
