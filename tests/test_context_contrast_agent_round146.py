import asyncio
import math
from types import SimpleNamespace

import pytest

from power_agent.full_support_value_math_round138 import conditional_update

def test_one_short_context_forward_matches_density_target_and_charges_token(monkeypatch):
    import power_agent.context_contrast_agent_round146 as module
    model=object.__new__(module.ContextContrastLLM);model.current_native_input_ids=list(range(100));model._client=None;model.api_base='http://model/v1'
    model._last_native_topk=[[[math.log(.7),11,None],[math.log(.2),12,None]]];model.process_deadline=None;model.short_context_score_tokens=0
    charges=[];model.returned_budget=SimpleNamespace(charge=charges.append)
    async def features(client,url,contexts,anchors,**kwargs):
        assert contexts==[(list(range(100))+[101,102])[-64:]] and anchors==[11,12]
        return [[-1.,1.]],[dict(meta_info=dict(completion_tokens=1,output_top_logprobs=[[[-2.2,11,None],[-.2,12,None]]]))]
    monkeypatch.setattr(module,'anchor_features',features)
    values,labels=asyncio.run(model._values([101,102],[11,12],SimpleNamespace(add_meta=lambda *a,**kw:None)))
    from power_agent.context_contrast_round145 import contrast_scores
    p=[7/9,2/9];scores=contrast_scores(p,[-1.,1.])
    actual=conditional_update(p,values,4.,'exponential')['guided_conditional']
    expected=conditional_update(p,scores,1.,'exponential')['guided_conditional']
    assert actual==pytest.approx(expected) and charges==[1] and model.short_context_score_tokens==1
    assert all(0<=v<=1 for v in values)
