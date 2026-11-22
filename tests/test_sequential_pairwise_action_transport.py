import asyncio
import math
from types import SimpleNamespace

import pytest

from power_agent.sequential_pairwise_action_transport import SequentialPairwiseActionTransport


def actor_with_client(fail_second=False):
    actor = object.__new__(SequentialPairwiseActionTransport)
    calls = []
    async def post(url, **kwargs):
        calls.append(kwargs['json'])
        if fail_second and len(calls) == 2:
            raise TimeoutError('second echo did not return')
        token = kwargs['json']['input_ids'][0][-1]
        meta = dict(prompt_tokens=4, completion_tokens=1,
            cached_tokens=3 if len(calls) == 2 else 0,
            input_token_logprobs=[[math.log(.8 if token == 65 else .2), token]])
        return SimpleNamespace(raise_for_status=lambda: None,
            json=lambda: [dict(meta_info=meta)])
    tokenizer = SimpleNamespace(encode=lambda s, **kw: SimpleNamespace(ids=[ord(c) for c in s]))
    actor._llm = SimpleNamespace(tokenizer=tokenizer, api_base='http://test/v1',
        _client=SimpleNamespace(post=post), model_name='test')
    actor._public_value_enabled = True
    actor._public_values = {}
    actor._value_prompt = lambda state: 'one'
    actor._require_sampling_budget = lambda boundary: None
    actor._sampling_deadline = float('inf')
    actor._critic_requests = actor._critic_prompt_tokens = actor._critic_completion_tokens = 0
    actor._critic_wall_seconds = actor._proposal_spent_sec = 0.
    actor._aux_responses = []
    actor._event = lambda *args, **kwargs: None
    actor.returned_budget = SimpleNamespace(used=0, allowance=lambda n: n)
    actor.returned_budget.charge = lambda n: setattr(actor.returned_budget, 'used', actor.returned_budget.used+n)
    return actor, calls


def test_echoes_share_prefix_and_preserve_normalized_pair_score_and_usage():
    actor, calls = actor_with_client()
    asyncio.run(actor._prepare_exact_comparison(None, None))
    assert len(calls) == actor._critic_requests == 2
    assert calls[0]['input_ids'][0][:-1] == calls[1]['input_ids'][0][:-1]
    assert actor._public_values['one'] == pytest.approx(.8)
    assert actor.returned_budget.used == actor._critic_completion_tokens == 2
    assert sum(r.usage.completion_tokens for r in actor._aux_responses) == 2
    assert sum(r.usage.cache_tokens for r in actor._aux_responses) == 3
    asyncio.run(actor._prepare_exact_comparison(None, None))
    assert len(calls) == 2


def test_first_returned_echo_remains_charged_when_second_request_fails():
    actor, calls = actor_with_client(fail_second=True)
    with pytest.raises(TimeoutError):
        asyncio.run(actor._prepare_exact_comparison(None, None))
    assert len(calls) == 2
    assert actor.returned_budget.used == actor._critic_completion_tokens == 1
    assert len(actor._aux_responses) == 1
    assert actor._public_values == {}
