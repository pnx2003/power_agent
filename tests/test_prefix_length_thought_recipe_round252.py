import asyncio
import copy
import math
from types import SimpleNamespace

import pytest

from power_agent.prefix_length_thought_recipe_round252 import PrefixLengthThoughtLLM
from power_agent.length_thought_audit_round252 import audit_length_thought_reply


def model_for(replies,*,enabled=True,prior=(),cap=80000):
    model=object.__new__(PrefixLengthThoughtLLM)
    model.phase_think_end_id=248069
    model.phase_existing_reply_ids=list(prior)
    model.phase_records=[]
    model.phase_emit=lambda record:None
    model.recipe_records=[]
    model.recipe_emit=lambda record:None
    model.stop_token_ids=[248044,248046]
    model.max_tokens=cap
    model.relax_long_thought=enabled
    charges,wire=[],[]
    model.returned_budget=SimpleNamespace(allowance=lambda n:n,charge=charges.append)
    remaining=iter(replies)
    async def generate(payload):
        ids,finish=next(remaining)
        native=payload['sampling_params']['top_k']==-1
        raw=[[math.log(.001 if native else .6),i,None] for i in ids]
        tops=([[[math.log(.95/64),140000+j,None] for j in range(64)] for i in ids] if native else
              [[[math.log(.6),i,None],[math.log(.36),88,None],[math.log(.04),89,None]] for i in ids])
        response=dict(meta_info=dict(output_token_logprobs=raw,output_top_logprobs=tops,
                                     finish_reason=dict(type=finish)))
        wire.append(dict(payload=copy.deepcopy(payload),response=response))
        return response
    model._post_generate=generate
    return model,charges,wire


def run(model,cap,prefix=(100,)):
    return asyncio.run(model._generate_suffix_at_temperature(
        list(prefix),cap,SimpleNamespace(add_meta=lambda *a,**kw:None),.6))


def sample(ids,base,q):
    return dict(completion_token_ids=ids,base_logprobs=base,proposal_logprobs=q)


def test_natural_short_thought_preserves_code_and_every_token():
    model,charges,wire=model_for([([7,248069],'stop'),([8,248046],'stop')],cap=8)
    ids,base,q,stopped=run(model,8)
    assert ids==[7,248069,8,248046] and stopped and charges==[2,2]
    assert all(w['payload']['sampling_params']['temperature']==.6 for w in wire)
    assert [r['phase'] for r in model.phase_records]==['short_thought','action']
    assert audit_length_thought_reply(wire,sample(ids,base,q),reply_cap=8)['consistent']


@pytest.mark.parametrize('enabled',[True,False])
def test_full_production_boundary_changes_only_remaining_thought_and_restores_code_action(enabled):
    model,charges,wire=model_for([([7]*8192,'length'),([8,248069],'stop'),([9,248046],'stop')],
                                  enabled=enabled,cap=8196)
    ids,base,q,stopped=run(model,8196)
    assert stopped and charges==[8192,2,2] and len(ids)==8196
    assert wire[1]['payload']['input_ids']==[100]+[7]*8192
    assert wire[2]['payload']['input_ids']==[100]+[7]*8192+[8,248069]
    assert [w['payload']['sampling_params']['max_new_tokens'] for w in wire]==[8192,4,2]
    assert [w['payload']['sampling_params']['top_k'] for w in wire]==[20,-1 if enabled else 20,20]
    assert base==q==model._last_experience_scores['new_target_logprobs']
    assert base[8192:8194]==pytest.approx([math.log(.001) if enabled else math.log(.6/.96)]*2)
    assert model.stop_token_ids==[248044,248046]
    assert audit_length_thought_reply(wire,sample(ids,base,q),reply_cap=8196,enabled=enabled)['consistent']


def test_cap_does_not_force_thinking_close_or_discard_prefix():
    model,charges,wire=model_for([([7]*8192,'length'),([8]*3,'length')],cap=8195)
    ids,base,q,stopped=run(model,8195)
    assert not stopped and ids==[7]*8192+[8]*3 and charges==[8192,3]
    assert len(wire)==2 and 248069 not in ids
    assert audit_length_thought_reply(wire,sample(ids,base,q),reply_cap=8195)['consistent']


@pytest.mark.parametrize('closed',[True,False])
def test_resumed_reply_uses_actual_prior_and_remaining_allowance(closed):
    prior=[7]*8192+([248069] if closed else [])
    reply=[([8,248046],'stop')] if closed else [([8,248069],'stop'),([9,248046],'stop')]
    model,charges,wire=model_for(reply,prior=prior,cap=len(prior)+4)
    ids,base,q,stopped=run(model,80000,prefix=[100]+prior)
    assert stopped and sum(charges)==len(ids)
    assert wire[0]['payload']['sampling_params']['top_k']==(20 if closed else -1)
    assert wire[0]['payload']['sampling_params']['max_new_tokens']==4
    assert audit_length_thought_reply(wire,sample(ids,base,q),reply_cap=len(prior)+4,prior=prior)['consistent']


def test_independent_replay_rejects_wrong_profile_prefix_and_published_density():
    prior=[7]*8192
    model,_,wire=model_for([([8,248069],'stop'),([9,248046],'stop')],prior=prior,cap=8196)
    ids,base,q,_=run(model,4,prefix=[100]+prior)
    original=sample(ids,base,q)
    for mutation in ['profile','prefix','density']:
        changed=copy.deepcopy(wire);published=copy.deepcopy(original)
        if mutation=='profile':changed[0]['payload']['sampling_params']['top_k']=20
        elif mutation=='prefix':changed[1]['payload']['input_ids'][-1]=999
        else:published['base_logprobs'][0]+=.1
        assert not audit_length_thought_reply(changed,published,reply_cap=8196,prior=prior)['consistent']
