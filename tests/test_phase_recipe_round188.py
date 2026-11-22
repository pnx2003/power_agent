import asyncio
import math
import copy
from types import SimpleNamespace

import pytest

from power_agent.phase_recipe_round188 import PhaseRecipeLLM
from scripts.audit_phase_recipe_round188 import audit_phase_reply


def model_for(replies,prior=(),coding=True):
    model=object.__new__(PhaseRecipeLLM)
    model.enable_code_recipe=True
    model.phase_think_end_id=248069
    model.phase_action_code=coding
    model.phase_existing_reply_ids=list(prior)
    model.phase_records=[]
    model.phase_emit=lambda record:None
    model.recipe_records=[]
    model.recipe_emit=lambda record:None
    model.stop_token_ids=[248044,248046]
    charges,requests=[],[]
    model.test_wire=[]
    model.returned_budget=SimpleNamespace(allowance=lambda n:n,charge=charges.append)
    remaining=iter(replies)
    async def generate(payload):
        requests.append(payload)
        ids,finish=next(remaining)
        response = dict(meta_info=dict(output_token_logprobs=[[math.log(.6),i,None] for i in ids],
            output_top_logprobs=[[[math.log(.6),i,None],[math.log(.36),88,None],[math.log(.04),89,None]] for i in ids],
            finish_reason=dict(type=finish)))
        model.test_wire.append(dict(payload=copy.deepcopy(payload),response=response))
        return response
    model._post_generate=generate
    return model,charges,requests


@pytest.mark.parametrize('coding',[True,False])
def test_natural_marker_is_kept_and_both_stages_share_one_reply_budget(coding):
    thought=[10,11,12,248069];action=[13,14,248046]
    model,charges,requests=model_for([(thought,'stop'),(action,'stop')],coding=coding)
    ids,base,q,stopped=asyncio.run(model._generate_suffix_at_temperature(
        [100,101],7,SimpleNamespace(add_meta=lambda *a,**kw:None),.6))
    assert ids==thought+action and stopped and charges==[4,3]
    assert requests[1]['input_ids']==[100,101]+thought
    p0,p1=[r['sampling_params']for r in requests]
    assert (p0['temperature'],p0['presence_penalty'],p0['max_new_tokens'])==(1.,1.5,7)
    assert (p1['temperature'],p1['presence_penalty'],p1['max_new_tokens'])==((.6,0.,3)if coding else(1.,1.5,3))
    assert 248069 in p0['stop_token_ids'] and 248069 not in p1['stop_token_ids']
    assert model.stop_token_ids==[248044,248046]
    assert base==pytest.approx([math.log(.6/.96)]*7)
    assert q==base==model._last_experience_scores['new_target_logprobs']


def test_reply_cap_does_not_force_a_thought_close_or_start_an_extra_request():
    model,charges,requests=model_for([([10,11,12],'length')])
    ids,_,_,stopped=asyncio.run(model._generate_suffix_at_temperature(
        [100],3,SimpleNamespace(add_meta=lambda *a,**kw:None),.6))
    assert ids==[10,11,12] and not stopped and charges==[3] and len(requests)==1
    assert model.stop_token_ids==[248044,248046]


def test_direct_role_end_does_not_generate_an_action_again():
    model,charges,requests=model_for([([10,248046],'stop')])
    ids,_,_,stopped=asyncio.run(model._generate_suffix_at_temperature(
        [100],80000,SimpleNamespace(add_meta=lambda *a,**kw:None),.6))
    assert ids==[10,248046] and stopped and len(requests)==1 and charges==[2]


def test_thought_close_at_the_cap_is_not_an_end_of_reply():
    model,charges,requests=model_for([([10,248069],'stop')])
    ids,_,_,stopped=asyncio.run(model._generate_suffix_at_temperature(
        [100],2,SimpleNamespace(add_meta=lambda *a,**kw:None),.6))
    assert ids==[10,248069] and not stopped and len(requests)==1 and charges==[2]


def test_resumed_action_does_not_reopen_thinking_or_duplicate_its_prefix():
    prior=[10,248069]
    model,charges,requests=model_for([([11,248046],'stop')],prior=prior)
    ids,_,_,stopped=asyncio.run(model._generate_suffix_at_temperature(
        [100]+prior,2,SimpleNamespace(add_meta=lambda *a,**kw:None),.6))
    assert ids==[11,248046] and stopped and charges==[2]
    assert len(requests)==1 and requests[0]['sampling_params']['temperature']==.6
    assert requests[0]['input_ids']==[100]+prior
    assert model.phase_records[0]['phase']=='action'


@pytest.mark.parametrize('mutation',[None,'temperature','prefix','tokens','density','cap'])
def test_audit_physical_stages_and_reject_changed_policy_or_publication(mutation):
    model,_,_=model_for([([10,248069],'stop'),([11,248046],'stop')])
    ids,base,q,_=asyncio.run(model._generate_suffix_at_temperature(
        [100],7,SimpleNamespace(add_meta=lambda *a,**kw:None),.6))
    published=dict(completion_token_ids=ids,base_logprobs=base,proposal_logprobs=q)
    wire=model.test_wire
    if mutation=='temperature': wire[1]['payload']['sampling_params']['temperature']=1.
    if mutation=='prefix': wire[1]['payload']['input_ids']=[100]
    if mutation=='tokens': published['completion_token_ids']=ids[:-1]
    if mutation=='density': published['proposal_logprobs']=q[:-1]+[0.]
    if mutation=='cap': wire[1]['payload']['sampling_params']['max_new_tokens']=7
    result=audit_phase_reply(wire,published,reply_cap=7)
    assert result['consistent'] is (mutation is None)
