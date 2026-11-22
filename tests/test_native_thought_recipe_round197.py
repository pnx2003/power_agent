import asyncio
import copy
import math
from types import SimpleNamespace

import pytest

from power_agent.native_thought_recipe_round197 import NativeThoughtRecipeLLM
from scripts.audit_native_thought_recipe_round197 import audit_native_thought_reply


def model_for(replies,*,coding=True,prior=(),cap=80000):
    model=object.__new__(NativeThoughtRecipeLLM)
    model.phase_think_end_id=248069
    model.phase_action_code=coding
    model.phase_existing_reply_ids=list(prior)
    model.phase_records=[]
    model.phase_emit=lambda r:None
    model.recipe_records=[]
    model.recipe_emit=lambda r:None
    model.stop_token_ids=[248044,248046]
    model.max_tokens=cap
    charges,wire=[],[]
    model.returned_budget=SimpleNamespace(allowance=lambda n:n,charge=charges.append)
    remaining=iter(replies)
    async def generate(payload):
        ids,finish=next(remaining)
        native=payload['sampling_params']['top_k']==-1
        raw=[[math.log(.001 if native else .6),i,None]for i in ids]
        tops=([[[math.log(.95/64),140000+j,None]for j in range(64)]for i in ids] if native else
              [[[math.log(.6),i,None],[math.log(.36),88,None],[math.log(.04),89,None]]for i in ids])
        response=dict(meta_info=dict(output_token_logprobs=raw,output_top_logprobs=tops,
                                     finish_reason=dict(type=finish)))
        wire.append(dict(payload=copy.deepcopy(payload),response=response))
        return response
    model._post_generate=generate
    return model,charges,wire


@pytest.mark.parametrize('coding',[True,False])
def test_native_thinking_can_sample_outside_top64_and_action_density_uses_its_actual_profile(coding):
    model,charges,wire=model_for([([7,248069],'stop'),([8,248046],'stop')],coding=coding)
    ids,base,q,stopped=asyncio.run(model._generate_suffix_at_temperature(
        [100],6,SimpleNamespace(add_meta=lambda *a,**kw:None),.6))
    assert ids==[7,248069,8,248046] and stopped and charges==[2,2]
    assert base[:2]==pytest.approx([math.log(.001)]*2)
    assert base[2:]==pytest.approx([math.log(.6/.96)if coding else math.log(.001)]*2)
    assert base==q==model._last_experience_scores['new_target_logprobs']
    first,second=[w['payload']['sampling_params']for w in wire]
    assert (first['temperature'],first['top_p'],first['top_k'],first['presence_penalty'])==(1.,1.,-1,0.)
    assert second['max_new_tokens']==4
    assert (second['temperature'],second['top_p'],second['top_k'])==((.6,.95,20)if coding else(1.,1.,-1))
    assert wire[1]['payload']['input_ids']==[100,7,248069]
    audit=audit_native_thought_reply(wire,dict(completion_token_ids=ids,base_logprobs=base,
        proposal_logprobs=q),reply_cap=6,action_code=coding)
    assert audit['consistent'] and model.stop_token_ids==[248044,248046]


def test_wrong_thinking_filter_is_rejected():
    model,_,wire=model_for([([7,248069],'stop'),([8,248046],'stop')])
    ids,base,q,_=asyncio.run(model._generate_suffix_at_temperature(
        [100],6,SimpleNamespace(add_meta=lambda *a,**kw:None),.6))
    wire[0]['payload']['sampling_params'].update(top_p=.95,top_k=20)
    assert not audit_native_thought_reply(wire,dict(completion_token_ids=ids,base_logprobs=base,
        proposal_logprobs=q),reply_cap=6)['consistent']


def test_native_thinking_length_cap_does_not_inject_a_boundary_or_extra_request():
    model,charges,wire=model_for([([7,8,9],'length')])
    ids,_,_,stopped=asyncio.run(model._generate_suffix_at_temperature(
        [100],3,SimpleNamespace(add_meta=lambda *a,**kw:None),.6))
    assert ids==[7,8,9]and not stopped and charges==[3]and len(wire)==1


@pytest.mark.parametrize('coding',[True,False])
def test_resumed_action_uses_only_remaining_total_reply_allowance(coding):
    model,charges,wire=model_for([([8,248046],'stop')],coding=coding,prior=[7,248069],cap=6)
    ids,_,_,stopped=asyncio.run(model._generate_suffix_at_temperature(
        [100,7,248069],6,SimpleNamespace(add_meta=lambda *a,**kw:None),.6))
    assert ids==[8,248046]and stopped and charges==[2]and len(wire)==1
    assert wire[0]['payload']['sampling_params']['max_new_tokens']==4
    assert wire[0]['payload']['sampling_params']['top_k']==(20 if coding else -1)


def test_native_thinking_interrupted_boundary_keeps_pending_action_unknown():
    model,_,wire=model_for([([7,248069],'stop'),([8,248046],'stop')])
    asyncio.run(model._generate_suffix_at_temperature([100],6,SimpleNamespace(add_meta=lambda *a,**kw:None),.6))
    audit=audit_native_thought_reply(wire[:1],None,reply_cap=6,pending_payload=wire[1]['payload'])
    assert audit['consistent']and audit['pending_response_unknown']and not audit['published_reply_checked']
