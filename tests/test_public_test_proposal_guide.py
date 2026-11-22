import asyncio
import json
from types import SimpleNamespace

import pytest

from power_agent.public_test_proposal_guide import PublicTestProposalGuide
from power_agent.sampling_cost import DecodeLedger
from power_agent.diagnostic_experience_power import ReturnedTokenBudget


def fixture():
    actor=object.__new__(PublicTestProposalGuide)
    actor._public_audit_attempted=False;actor._public_audit_timeout_sec=30.
    import time
    actor._sampling_deadline=time.monotonic()+60;actor._proposal_spent_sec=0.
    actor._parse=lambda r:(r.commands,r.complete,'','','')
    actor._event=lambda *args,**kwargs:None
    actor._aux_responses=[];actor._decode_ledger=DecodeLedger(proposal_token_limit=20)
    return actor


def test_audit_does_not_preempt_primary_work_or_first_completion():
    actor=fixture()
    async def forbidden(prompt):raise AssertionError('no audit before primary work is observed')
    actor._generate_public_audit=forbidden
    working=SimpleNamespace(complete=True,commands=[SimpleNamespace(keystrokes='repair\n')])
    assert asyncio.run(actor._select_action_response(None,None,'state',working,True)) is working
    empty=SimpleNamespace(complete=True,commands=[])
    assert asyncio.run(actor._select_action_response(None,None,'state',empty,False)) is empty
    assert not actor._public_audit_attempted


def test_once_only_executable_audit_selected_and_recorded_as_proposal():
    actor=fixture();calls=[]
    primary=SimpleNamespace(complete=True,commands=[])
    candidate=SimpleNamespace(complete=False,commands=[SimpleNamespace(keystrokes='python /tmp/check.py\n')],
        extra=dict(generation_status='complete'),completion_token_ids=[1,2,3],
        usage=SimpleNamespace(completion_tokens=3),content='public check')
    async def generated(prompt):calls.append(prompt);return candidate
    actor._generate_public_audit=generated
    assert asyncio.run(actor._select_action_response(None,None,'public state',primary,True)) is candidate
    assert asyncio.run(actor._select_action_response(None,None,'later state',primary,True)) is primary
    assert calls==['public state'] and actor._decode_ledger.proposal_tokens==3
    assert actor._aux_responses==[candidate]


@pytest.mark.parametrize('fails',[False,True])
def test_public_test_generator_isolates_task_and_restores_future_guide(fails):
    actor=fixture();actor._public_audit_token_cap=4096
    actor._mh_finishing_reserve_tokens=8;actor.returned_budget=ReturnedTokenBudget(100)
    actor._task_instruction='Write the literal requested contents.';actor._sampling_seed=3
    model=SimpleNamespace(experience_guide='prior solution lesson');calls=[]
    def configure(guide,alpha,beta):model.experience_guide=guide
    model.configure_experience=configure
    async def generate(**kwargs):
        calls.append((model.experience_guide,kwargs))
        if fails:raise RuntimeError('request failed')
        return 'candidate'
    model.continue_action_response=generate;actor._llm=model
    if fails:
        with pytest.raises(RuntimeError):asyncio.run(actor._generate_public_audit('previous assistant claims'))
    else:assert asyncio.run(actor._generate_public_audit('previous assistant claims'))=='candidate'
    assert model.experience_guide=='prior solution lesson' and calls[0][0]==''
    payload=json.loads(calls[0][1]['prompt'])
    assert set(payload)=={'original_task','candidate_commands_already_executed'}
    assert calls[0][1]['max_new_tokens']==20
    assert [m['role'] for m in calls[0][1]['message_history']]==['system']
