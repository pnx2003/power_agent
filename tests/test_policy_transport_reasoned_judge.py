import asyncio
import random
import time
from types import SimpleNamespace

import pytest
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from power_agent.policy_transport_reasoned_judge import PolicyTransportReasonedJudge,ReasonedJudgeLedger


@pytest.mark.parametrize('text,finish,choice,accept',[
    ('Check observed state. </think>\nA',{'type':'stop'},'A',True),
    ('Check observed state. </think>\nB',{'type':'stop'},'B',False),
    ('Check observed state. </think>\nA',{'type':'length'},None,False),
    ('Check observed state. </think>\nBoth are good.',{'type':'stop'},None,False),
])
def test_verdict_abstention_charges_all_returned_thinking(text,finish,choice,accept):
    actor=object.__new__(PolicyTransportReasonedJudge)
    prompt='public state<|im_start|>assistant\n<think>\n</think>\n\n'
    actor._pair_prompt=lambda states:(prompt,0,False)
    actor._public_values={};actor._require_sampling_budget=lambda _:None
    actor._pair_preference_scale=1.;actor._rng=random.Random(3)
    actor._reasoned_critic_tokens=20;actor._mh_finishing_reserve_tokens=8
    actor.returned_budget=ReturnedTokenBudget(100)
    actor._decode_ledger=ReasonedJudgeLedger(proposal_token_limit=30,incumbent_tokens=10,proposal_tokens=3)
    actor._sampling_deadline=time.monotonic()+60;actor._action_score_timeout_sec=30.
    actor._sampling_seed=7;actor._critic_requests=0
    actor._critic_wall_seconds=actor._proposal_spent_sec=0.
    actor._critic_prompt_tokens=actor._critic_completion_tokens=0
    actor._aux_responses=[];events=[];calls=[]
    actor._event=lambda name,**kw:events.append((name,kw))
    async def post(url,timeout,json):
        calls.append(json)
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:[dict(text=text,
            meta_info=dict(completion_tokens=7,prompt_tokens=3,cached_tokens=1,finish_reason=finish))])
    actor._llm=SimpleNamespace(api_base='http://test/v1',model_name='test',_client=SimpleNamespace(post=post),
        tokenizer=SimpleNamespace(encode=lambda *args,**kwargs:SimpleNamespace(ids=[1,2,3])))
    candidate=SimpleNamespace(extra={'reference_proposal_component':'guided'})
    ready=asyncio.run(actor._prepare_action_comparison(None,'state',None,candidate,[None,None]))
    assert ready is accept
    assert actor.returned_budget.used==7
    assert actor._decode_ledger.critic_tokens==7 and actor._decode_ledger.proposal_tokens==3
    assert actor._decode_ledger.remaining()==20
    assert actor._critic_requests==1 and actor._critic_completion_tokens==7
    assert actor._aux_responses[0].usage.completion_tokens==7
    assert calls[0]['sampling_params']['max_new_tokens']==20
    assert calls[0]['return_logprob'] is False and 'token_ids_logprob' not in calls[0]
    assert next(v for k,v in events if k=='reasoned_critic_returned')['choice']==choice
    if choice is None:
        assert prompt not in actor._public_values
        assert any(k=='reasoned_critic_abstention' for k,v in events)


def test_critic_exhausts_optional_credit_without_becoming_proposal_generation():
    ledger=ReasonedJudgeLedger(proposal_token_limit=12)
    ledger.charge(4,False);ledger.critic_tokens+=8
    assert ledger.remaining()==0 and not ledger.allows(1)
    summary=ledger.summary()
    assert summary['proposal_generated_tokens']==4 and summary['critic_generated_tokens']==8
    assert summary['proposal_token_credit']==0
