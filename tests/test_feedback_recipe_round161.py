import asyncio
import math
from types import SimpleNamespace

import pytest

from power_agent.code_recipe_sampling_round157 import CodeRecipeLLM
from power_agent.feedback_recipe_round161 import feedback_parameters


def test_recovery_uses_latest_public_delta_and_resets_after_success():
    params, triggered = feedback_parameters('Current Terminal Screen:\nValueError: old failure\nNew Terminal Output:\nbuild complete\nroot@vm#')
    assert not triggered and params == dict(temperature=.6, presence_penalty=0.)
    params, triggered = feedback_parameters('New Terminal Output:\nTraceback (most recent call last):\n  File "main.py"\nValueError: bad\n')
    assert triggered and params == dict(temperature=1., presence_penalty=1.5)


def test_recovery_parameters_reach_single_physical_request_and_scores():
    model = object.__new__(CodeRecipeLLM)
    model.enable_code_recipe = True
    model.recipe_parameters = dict(temperature=1., presence_penalty=1.5)
    model.returned_budget = SimpleNamespace(allowance=lambda n: n, charge=lambda n: charges.append(n))
    model.stop_token_ids = [99]
    model.recipe_records = []
    model.recipe_emit = lambda r: None
    charges, requests = [], []
    async def generate(payload):
        requests.append(payload)
        assert payload['sampling_params']['temperature'] == 1.
        assert payload['sampling_params']['presence_penalty'] == 1.5
        return dict(meta_info=dict(output_token_logprobs=[[math.log(.5), 1, None]],
            output_top_logprobs=[[[math.log(.5), 1, None], [math.log(.46), 2, None], [math.log(.04), 3, None]]],
            finish_reason=dict(type='length')))
    model._post_generate = generate
    result = asyncio.run(model._generate_suffix_at_temperature(
        [100, 101], 80000, SimpleNamespace(add_meta=lambda *a, **kw: None), 1.))
    assert result[1] == pytest.approx([math.log(.5 / .96)])
    assert len(requests) == 1 and charges == [1]


def test_parameters_refresh_after_each_actual_tool_transition(monkeypatch):
    from power_agent.feedback_recipe_round161 import FeedbackRecipeAgent
    from power_agent.live_feedback_recipe_round164 import LiveFeedbackRecipeAgent
    model = object.__new__(LiveFeedbackRecipeAgent)
    model._llm = SimpleNamespace()
    model.feedback_recipe_states = []
    outputs = iter(['New Terminal Output:\nValueError: invalid input\n',
                    'New Terminal Output:\nall checks passed\n'])
    async def transition(self, turn, session, pending_completion, **kwargs):
        return next(outputs), False, False
    monkeypatch.setattr(FeedbackRecipeAgent, '_advance_turn_in_branch', transition)
    async def run():
        await model._advance_turn_in_branch(SimpleNamespace(sample_id='1'), None, False)
        assert model._llm.recipe_parameters == dict(temperature=1., presence_penalty=1.5)
        assert model._incumbent_temperature == 1.
        await model._advance_turn_in_branch(SimpleNamespace(sample_id='2'), None, False)
        assert model._llm.recipe_parameters == dict(temperature=.6, presence_penalty=0.)
        assert model._incumbent_temperature == .6
    asyncio.run(run())
