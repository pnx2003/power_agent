import asyncio
import math
from types import SimpleNamespace

import pytest

from power_agent.loop_aware_recipe_round183 import LoopAwareRecipeLLM, thought_loop_parameters


def test_only_current_open_thought_loops_trigger():
    ids = list(range(8))*64
    assert thought_loop_parameters(ids, 77)[0] == dict(temperature=1., presence_penalty=1.5)
    assert thought_loop_parameters(list(range(512)), 777)[0]['temperature'] == .6
    assert thought_loop_parameters([77]+ids, 77)[0]['temperature'] == .6


@pytest.mark.parametrize('enabled,closed,expected', [(True,False,1.), (False,False,.6), (True,True,.6)])
def test_all_tokens_and_actual_densities_survive_chunk_transition(enabled, closed, expected):
    model = object.__new__(LoopAwareRecipeLLM)
    model.enable_code_recipe = True
    model.loop_intervention_enabled = enabled
    model.loop_chunk_size = 1024
    model.loop_think_end_id = 77
    model.loop_decisions = []
    model.loop_emit = lambda r: None
    model.recipe_records = []
    model.recipe_emit = lambda r: None
    charges, requests = [], []
    model.returned_budget = SimpleNamespace(allowance=lambda n: n, charge=charges.append)
    model.stop_token_ids = [99]
    first = list(range(8))*128
    if closed:
        first[0] = 77

    async def generate(payload):
        requests.append(payload)
        ids = first if len(requests)==1 else [99]
        assert payload['sampling_params']['max_new_tokens'] == (1024 if len(requests)==1 else 1)
        return dict(meta_info=dict(
            output_token_logprobs=[[math.log(.6),i,None] for i in ids],
            output_top_logprobs=[[[math.log(.6),i,None],[math.log(.36),88,None],[math.log(.04),89,None]] for i in ids],
            finish_reason=dict(type='length' if len(requests)==1 else 'stop')))

    model._post_generate = generate
    result = asyncio.run(model._generate_suffix_at_temperature(
        [100,101],1025,SimpleNamespace(add_meta=lambda *a,**kw: None),.6))
    assert result[0] == first+[99] and result[3]
    assert requests[1]['input_ids'] == [100,101]+first
    assert requests[1]['sampling_params']['temperature'] == expected
    assert requests[1]['sampling_params']['presence_penalty'] == (1.5 if expected==1. else 0.)
    assert result[1] == pytest.approx([math.log(.6/.96)]*1025)
    assert result[2] == result[1] == model._last_experience_scores['new_target_logprobs']
    assert charges == [1024,1]


@pytest.mark.parametrize('closed',[False,True])
def test_resume_uses_the_current_reply_prefix_without_returning_it_twice(monkeypatch,closed):
    from power_agent.code_recipe_sampling_round157 import CodeRecipeLLM
    prior=([77] if closed else [])+list(range(8))*256
    model=object.__new__(LoopAwareRecipeLLM)
    model.loop_existing_reply_ids=prior
    model.loop_intervention_enabled=True
    model.loop_chunk_size=1024
    model.loop_think_end_id=77
    model.loop_decisions=[]
    model.loop_emit=lambda r:None
    model.recipe_records=[]
    model.returned_budget=SimpleNamespace(allowance=lambda n:n)
    async def chunk(self,prefix,cap,usage,temperature):
        assert prefix==[100,101]+prior
        assert temperature==(.6 if closed else 1.)
        return [99],[-.1],[-.1],True
    monkeypatch.setattr(CodeRecipeLLM,'_generate_suffix_at_temperature',chunk)
    result=asyncio.run(model._generate_suffix_at_temperature([100,101]+prior,1024,None,.6))
    assert result[0]==[99] and model.loop_decisions[0]['reply_tokens_before']==len(prior)
