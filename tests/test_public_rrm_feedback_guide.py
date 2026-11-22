import asyncio
import time
from types import SimpleNamespace

import httpx

from power_agent.public_rrm_feedback_guide import PublicRRMFeedbackGuide
from power_agent.policy_transport_reasoned_judge import ReasonedJudgeLedger
from power_agent.diagnostic_experience_power import ReturnedTokenBudget


def actor_fixture():
    a=object.__new__(PublicRRMFeedbackGuide)
    a._rrm_attempted=False;a._feedback_timeout_sec=10.;a._sampling_deadline=time.monotonic()+60
    a._rrm_requests=0;a._rrm_returned_tokens=0;a._rrm_wall_seconds=0.;a._proposal_spent_sec=0.
    a._rrm_api_base='http://local/v1';a._rrm_model='Agent-RRM';a._rrm_output_cap=10
    a._mh_finishing_reserve_tokens=8;a.returned_budget=ReturnedTokenBudget(100)
    a._decode_ledger=ReasonedJudgeLedger(proposal_token_limit=20);a._aux_responses=[]
    a._parse=lambda r:(r.commands,r.complete,'','','')
    a._rrm_messages=lambda c,p:[dict(role='user',content='observed public output')]
    a.events=[];a._event=lambda kind,**kw:a.events.append((kind,kw))
    return a


def install_critic(a,text,finish='stop'):
    calls=[]
    async def post(url,**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:dict(
            choices=[dict(finish_reason=finish,message=dict(content=text))],
            usage=dict(completion_tokens=3,prompt_tokens=7)))
    a._llm=SimpleNamespace(_client=SimpleNamespace(post=post))
    return calls


def test_invalid_critic_is_charged_and_cannot_generate_feedback_proposal():
    a=actor_fixture();calls=install_critic(a,'truncated thinking','length')
    async def forbidden(*args):raise AssertionError('invalid critic must abstain')
    a._feedback_candidate=forbidden;primary=SimpleNamespace(complete=True,commands=[])
    assert asyncio.run(a._select_action_response(None,None,'public state',primary,True)) is primary
    assert a.returned_budget.used==a._decode_ledger.critic_tokens==3
    assert len(a._aux_responses)==1 and calls[0]['json']['max_tokens']==10


def test_candidate_failure_preserves_already_returned_critic_cost_and_once_gate():
    a=actor_fixture();install_critic(a,'<critique>Read the actual output.</critique><score>0.4</score>')
    async def failed(*args):raise httpx.ReadTimeout('candidate timed out')
    a._feedback_candidate=failed;primary=SimpleNamespace(complete=True,commands=[])
    assert asyncio.run(a._select_action_response(None,None,'state',primary,True)) is primary
    assert asyncio.run(a._select_action_response(None,None,'later',primary,True)) is primary
    assert a.returned_budget.used==a._decode_ledger.critic_tokens==3 and a._rrm_requests==1
    assert next(v for k,v in a.events if k=='public_rrm_feedback_failed')['unreturned_usage_unknown']


def test_repair_requires_observed_next_turn_and_respects_remaining_optional_budget():
    a=actor_fixture();install_critic(a,'<critique>Wrong observed contents.</critique><score>0.2</score>')
    a._feedback_proposal_cap=8192;a._sampling_seed=3;a._llm.model_name='actor';calls=[]
    candidate=SimpleNamespace(content='repair',commands=[SimpleNamespace(keystrokes='repair\n')],complete=False,
        extra=dict(generation_status='complete'),completion_token_ids=[1,2],usage=SimpleNamespace(completion_tokens=2))
    async def generate(**kw):
        calls.append(kw);a.returned_budget.charge(2);return candidate
    a._llm.continue_action_response=generate
    primary=SimpleNamespace(complete=True,commands=[]);chat=SimpleNamespace(messages=[dict(role='user',content='public')])
    assert asyncio.run(a._select_action_response(None,chat,'state',primary,False)) is primary
    assert asyncio.run(a._select_action_response(None,chat,'state',primary,True)) is candidate
    assert calls[0]['max_new_tokens']==17 and calls[0]['message_history']==chat.messages
    assert a.returned_budget.used==a._decode_ledger.critic_tokens+a._decode_ledger.proposal_tokens==5
    assert 'may be wrong' in calls[0]['prompt']
