import asyncio
import math
from types import SimpleNamespace

import pytest

from power_agent.full_context_value_round143 import review_context,FullContextValueLLM

def test_review_keeps_early_history_and_exact_unfinished_native_tokens():
    text=[]
    tokenizer=SimpleNamespace(encode=lambda value,**kw:(text.append(value) or SimpleNamespace(ids=[9999])))
    prefix=list(range(4000));result=review_context(tokenizer,prefix,8000,dict(remaining_wall_seconds=12.))
    assert result==prefix+[8000,9999]
    assert 'UNFINISHED' in text[0] and 'remaining_wall_seconds' in text[0]

def test_live_critic_retains_full_context_and_charges_all_generated_labels(monkeypatch):
    import power_agent.full_context_value_round143 as module
    model=object.__new__(FullContextValueLLM);model.full_native_input_ids=[1,2];model.process_deadline=None
    charges=[];model.returned_budget=SimpleNamespace(limit=100000,used=0,charge=charges.append)
    model.max_tokens=80000;model.max_input_tokens=100;model.api_base='http://model/v1';model._client=None
    model.tokenizer=SimpleNamespace(encode=lambda value,**kw:SimpleNamespace(ids=[99]))
    contexts=[]
    async def features(client,url,inputs,anchors,**kwargs):
        contexts.extend(inputs);assert anchors==[32,33]
        row=dict(meta_info=dict(completion_tokens=1,output_top_logprobs=[[[-.3,32,None],[-1.3,33,None]]]))
        return [[.5,-.5],[.5,-.5]],[row,row]
    monkeypatch.setattr(module,'anchor_features',features)
    values,labels=asyncio.run(model._values([3,4],[5,6],SimpleNamespace(add_meta=lambda *a,**kw:None)))
    assert contexts==[[1,2,3,4,5,99],[1,2,3,4,6,99]]
    assert values==pytest.approx([1/(1+math.exp(-1))]*2)
    assert charges==[1,1] and labels==[-.3,-1.3,-.3,-1.3]
    model.max_input_tokens=6;contexts.clear()
    values,labels=asyncio.run(model._values([3,4],[5,6],None))
    assert contexts==[] and values==[.5,.5] and labels==[]
    assert model.value_query_mode=='identity_context_limit'
