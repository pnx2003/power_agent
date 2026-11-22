import asyncio
import time
from types import SimpleNamespace

import httpx
import pytest

from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from power_agent.guided_bounded_thought_judge import GuidedBoundedThoughtJudge
from power_agent.policy_transport_reasoned_judge import JudgeAbstention,ReasonedJudgeLedger


def fixture(credit=8,fail_last=False):
    actor=object.__new__(GuidedBoundedThoughtJudge)
    prompt='public pair<|im_start|>assistant\n<think>\n</think>\n\n'
    actor._value_prompt=lambda _:prompt;actor._public_values={}
    actor._require_sampling_budget=lambda _:None;actor._reasoned_critic_tokens=20
    actor._mh_finishing_reserve_tokens=8;actor.returned_budget=ReturnedTokenBudget(100)
    actor._decode_ledger=ReasonedJudgeLedger(proposal_token_limit=credit)
    actor._sampling_deadline=time.monotonic()+60;actor._action_score_timeout_sec=30.
    actor._sampling_seed=7;actor._critic_requests=0
    actor._critic_wall_seconds=actor._proposal_spent_sec=0.
    actor._critic_prompt_tokens=actor._critic_completion_tokens=0
    actor._aux_responses=[];events=[];calls=[]
    actor._event=lambda name,**kw:events.append((name,kw))
    async def post(url,timeout,json):
        calls.append(json)
        if fail_last and len(calls)==3:raise httpx.ReadTimeout('failed B echo')
        if len(calls)==1:
            row=dict(text='partial reasoning',meta_info=dict(completion_tokens=6,prompt_tokens=30,
                cached_tokens=10,finish_reason=dict(type='length')))
        else:
            token=json['input_ids'][0][-1]
            row=dict(text='auxiliary',meta_info=dict(completion_tokens=1,prompt_tokens=40,
                cached_tokens=20,finish_reason=dict(type='length'),
                input_token_logprobs=[[-.1 if token==ord('A') else -2.,token]]))
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:[row])
    actor._llm=SimpleNamespace(api_base='http://test/v1',model_name='test',
        _client=SimpleNamespace(post=post),tokenizer=SimpleNamespace(
            encode=lambda text,**kwargs:SimpleNamespace(ids=list(map(ord,text)))))
    return actor,prompt,calls,events


def test_truncated_thought_used_and_echo_cost_reserved_charged():
    actor,prompt,calls,events=fixture()
    asyncio.run(actor._prepare_exact_comparison(None,None))
    assert calls[0]['sampling_params']['max_new_tokens']==6
    assert calls[0]['sampling_params']['stop']==['</think>']
    assert actor._critic_requests==3 and actor.returned_budget.used==8
    assert actor._decode_ledger.critic_tokens==8 and actor._decode_ledger.remaining()==0
    assert sum(r.usage.completion_tokens for r in actor._aux_responses)==8
    assert actor._public_values[prompt]>.5
    echo=next(x for name,x in events if name=='bounded_thought_echo_input')
    assert echo['scoring_prompt'].endswith('partial reasoning</think>\n\n')
    assert all('token_ids_logprob' not in c for c in calls)


def test_last_echo_failure_retains_completed_usage_and_no_verdict():
    actor,prompt,calls,events=fixture(fail_last=True)
    with pytest.raises(httpx.ReadTimeout):asyncio.run(actor._prepare_exact_comparison(None,None))
    assert actor.returned_budget.used==actor._decode_ledger.critic_tokens==7
    assert sum(r.usage.completion_tokens for r in actor._aux_responses)==7
    assert prompt not in actor._public_values


def test_no_credit_for_thought_and_both_echoes_abstains_before_rpc():
    actor,prompt,calls,events=fixture(credit=2)
    with pytest.raises(JudgeAbstention):asyncio.run(actor._prepare_exact_comparison(None,None))
    assert not calls and actor.returned_budget.used==0
