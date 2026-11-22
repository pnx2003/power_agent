import asyncio
import math
import random
import time
from types import SimpleNamespace

import pytest

from power_agent.action_boundary_value_mh import (
    ActionBoundaryValueMH, action_value_prompt, acceptance_log_ratio,
)
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from power_agent.sampling_cost import DecodeLedger


def response(command,n=5,status='complete'):
    return SimpleNamespace(content=command,completion_token_ids=list(range(n)),
                           extra=dict(generation_status=status))


def fake_agent(proposed,current_value=.9,proposed_value=.1):
    actor=object.__new__(ActionBoundaryValueMH)
    actor._action_domain_limit=20
    actor._action_generation_serial=1
    actor._action_proposal_tokens=20
    actor._action_proposal_timeout_sec=60.
    actor._action_score_timeout_sec=15.
    actor._action_attempts=actor._action_accepts=0
    actor._action_timeouts=actor._action_invalid=0
    actor._sampling_seed=1;actor._sampling_deadline=time.monotonic()+200
    actor._proposal_spent_sec=0.
    actor._proposal_budget_sec=lambda:100.
    actor._mh_finishing_reserve_tokens=10
    actor._aux_responses=[];actor._public_values={}
    actor._public_value_lambda=2.
    actor.returned_budget=ReturnedTokenBudget(200)
    actor._decode_ledger=DecodeLedger(None,proposal_token_limit=100)
    actor._rng=SimpleNamespace(random=lambda:.8)
    actor._parse=lambda r:([SimpleNamespace(keystrokes=r.content)] if r.content else [],
                           False,'','','')
    events=[];actor._event=lambda event,**kw:events.append((event,kw))
    actor._value_prompt=lambda s:s.commands[0].keystrokes
    async def score(current,other):
        actor._public_values[actor._value_prompt(current)]=current_value
        actor._public_values[actor._value_prompt(other)]=proposed_value
    actor._prepare_exact_comparison=score
    class Model:
        calls=0
        async def continue_action_response(self,**kw):
            self.calls+=1
            assert kw['message_history']==['frozen_history']
            assert kw['prefix_token_ids']==[]
            assert kw['max_new_tokens']==actor._action_domain_limit
            actor.returned_budget.charge(len(proposed.completion_token_ids))
            return proposed
    model=Model();chat=SimpleNamespace(_model=model,messages=['frozen_history'])
    return actor,chat,events


def test_rejected_candidate_is_charged_and_does_not_execute_tools():
    current=response('current')
    proposed=response('other',7)
    actor,chat,events=fake_agent(proposed)
    selected=asyncio.run(actor._select_action_response(SimpleNamespace(turns=[]),chat,
                                                     'public state',current,False))
    assert selected is current
    assert actor.returned_budget.used==7
    assert actor._decode_ledger.proposal_tokens==7
    assert actor._aux_responses==[proposed]
    event=next(row for name,row in events if name=='action_boundary_proposal')
    assert not event['accepted'] and event['candidate_tools_executed']==0
    assert event['model_rescore_requests']==0


def test_protected_long_response_preserves_actor_without_generating_candidate():
    actor,chat,_=fake_agent(response('other'))
    current=response('current',21)
    selected=asyncio.run(actor._select_action_response(SimpleNamespace(turns=[]),chat,
                                                     'public state',current,False))
    assert selected is current and chat._model.calls==0


def test_capped_or_poll_candidate_is_a_self_transition_without_redrawing():
    for proposed in (response('other',20,'length'),response('',5)):
        actor,chat,events=fake_agent(proposed)
        current=response('current')
        selected=asyncio.run(actor._select_action_response(SimpleNamespace(turns=[]),chat,
                                                         'public state',current,False))
        assert selected is current and chat._model.calls==1
        assert actor._action_invalid==1
        assert not any(name=='action_boundary_proposal' for name,row in events)


def test_domain_is_frozen_from_budget_before_primary_response():
    actor,chat,events=fake_agent(response('other'))
    actor.returned_budget=ReturnedTokenBudget(50)
    actor._prepare_action_generation(SimpleNamespace(),chat._model,False)
    assert actor._action_domain_limit==19  # (50 - 10 - 2) / 2
    actor.returned_budget.charge(19)
    assert actor._action_domain_limit==19
    assert actor.returned_budget.allowance(actor._action_domain_limit)==19


def test_public_action_value_prompt_treats_proposed_commands_as_unexecuted():
    from harbor.agents.terminus_2.terminus_2 import Command
    cmd=Command('python inspect.py',.5)
    turn=SimpleNamespace(commands=[cmd],terminal_output='AssertionError',complete=False)
    prompt=action_value_prompt('repair task','frozen experience',[turn],[cmd],False)
    assert 'have NOT run' in prompt and 'AssertionError' in prompt
    assert 'proposed_unexecuted_action' in prompt
    assert 'verifier_result' not in prompt


def test_short_domain_kernel_balance_neutral_control_and_finite_reward_gain():
    q=[.25,.2,.35,.2];v=[.1,.9,.7,.4];r=[0,1,0,1];domain=[0,1]
    def kernel(lam):
        out=[[float(i==j) for j in range(4)] for i in range(4)]
        for i in domain:
            for j in domain:
                if i==j:continue
                a=min(1.,math.exp(acceptance_log_ratio(v[i],v[j],lam)))
                out[i][j]=q[j]*a;out[i][i]-=q[j]*a
        return out
    k=kernel(2.);target=[q[i]*math.exp(2*v[i]) for i in range(4)]
    target=[p/sum(target) for p in target]
    assert max(abs(target[i]*k[i][j]-target[j]*k[j][i]) for i in range(4) for j in range(4))<1e-14
    neutral=kernel(0.)
    assert [sum(q[i]*neutral[i][j] for i in range(4)) for j in range(4)]==pytest.approx(q)
    # Protected states retain exactly their original mass after a finite update.
    selected=[sum(q[i]*k[i][j] for i in range(4)) for j in range(4)]
    assert selected[2:]==pytest.approx(q[2:])
    gain=sum(selected[i]*r[i] for i in range(4))-sum(q[i]*r[i] for i in range(4))
    assert gain==pytest.approx(q[0]*q[1]*(1-math.exp(-2*(v[1]-v[0]))))
