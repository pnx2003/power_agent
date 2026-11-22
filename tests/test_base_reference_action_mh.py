import asyncio
import math
from types import SimpleNamespace

import pytest

from power_agent.base_reference_action_mh import (
    BaseReferenceActionMH,mixture_log_probability,reference_acceptance_ratio,
    binary_success_log_potential,
)


def test_binary_terminal_reward_uses_conditional_exponential_moment():
    probability=.01;lam=4.
    value=binary_success_log_potential(probability,lam)
    assert math.exp(value)==pytest.approx((1-probability)+probability*math.exp(lam))
    assert value>lam*probability
    assert binary_success_log_potential(.7,0.)==0.


def test_mixture_density_and_reference_ratio_preserve_original_target():
    p=[.2,.3,.5];m=[.6,.35,.05];v=[.2,.1,.9];weight=.5;lam=2.
    q=[(1-weight)*a+weight*b for a,b in zip(p,m)]
    target=[a*math.exp(lam*b) for a,b in zip(p,v)]
    flow=[[0.]*3 for _ in range(3)]
    for i in range(3):
        assert math.exp(mixture_log_probability(math.log(p[i]),math.log(m[i]),weight))==pytest.approx(q[i])
        for j in range(3):
            ratio=reference_acceptance_ratio(math.log(p[i]),math.log(p[j]),math.log(m[i]),math.log(m[j]),v[i],v[j],lam,weight)
            flow[i][j]=target[i]*q[j]*math.exp(min(0.,ratio))
    assert max(abs(flow[i][j]-flow[j][i]) for i in range(3) for j in range(3))<1e-14


def test_memory_component_uses_original_full_chat_prefix_after_primary_continuation():
    actor=object.__new__(BaseReferenceActionMH)
    actor._proposal_guide='frozen experience';actor._experience_proposal_weight=.5
    current=SimpleNamespace(prompt_token_ids=[101,102,11,12],completion_token_ids=[11,12,13],
        extra=dict(target_logprobs=[-.2,-.3,-.5],context_budget=dict(continuation_prefix_tokens=2)))
    proposed=SimpleNamespace(prompt_token_ids=[201,202],completion_token_ids=[21,22],
        extra=dict(reference_proposal_component='memory',dual_logprobs=dict(proposal_logprobs=[-.1,-.3])))
    calls=[]
    async def score(model,prefix,response,offset=0):
        calls.append((prefix,response.completion_token_ids))
        return [-1.,-1.] if response is proposed else [-1.,-1.,-1.]
    actor._density_score=score
    asyncio.run(actor._prepare_action_density(SimpleNamespace(_model=object()),'state',current,proposed))
    assert calls==[([101,102],[21,22]),([201,202],[11,12,13])]
    assert actor._action_density==dict(p0_current=-1.,p0_proposed=-2.,qm_current=-3.,qm_proposed=-.4)
    assert proposed.extra['target_logprobs']==[-1.,-1.]


def test_candidate_restores_original_context_after_generation_failure():
    actor=object.__new__(BaseReferenceActionMH)
    actor._proposal_guide='memory';actor._experience_proposal_weight=.5
    actor._rng=SimpleNamespace(random=lambda:0.)
    actor._reference_anchor_reasoning=False
    actor._action_domain_limit=20
    configured=[]
    class Model:
        def configure_experience(self,*args):configured.append(args)
        async def continue_action_response(self,**kwargs):
            assert kwargs['prompt']=='statememory'
            raise TimeoutError('native generation exceeded its allocated window')
    with pytest.raises(TimeoutError):
        asyncio.run(actor._generate_action_candidate(SimpleNamespace(_model=Model(),messages=[]),'state',3))
    assert configured==[('memory',1.,1.),('',1.,1.)]


def test_retained_reasoning_is_conditioned_on_and_only_new_suffix_is_charged():
    from power_agent.diagnostic_experience_power import ReturnedTokenBudget
    from power_agent.sampling_cost import DecodeLedger
    actor=object.__new__(BaseReferenceActionMH)
    actor._proposal_guide='memory';actor._experience_proposal_weight=.5
    actor._reference_anchor_reasoning=True;actor._action_domain_limit=20
    actor._rng=SimpleNamespace(random=lambda:0.)
    actor.returned_budget=ReturnedTokenBudget(100)
    actor._decode_ledger=DecodeLedger(None,proposal_token_limit=100)
    current=SimpleNamespace(completion_token_ids=[11,999,21,22],prompt_token_ids=[101,102],
        extra=dict(target_logprobs=[-1.,-2.,-.3,-.4]))
    candidate=SimpleNamespace(completion_token_ids=[11,999,31,32],prompt_token_ids=[201,202,11,999],
        usage=SimpleNamespace(completion_tokens=2),extra=dict(
            context_budget=dict(continuation_prefix_tokens=2),target_logprobs=[-1.,-2.,-.5,-.7],
            dual_logprobs=dict(proposal_logprobs=[-1.,-2.,-.5,-.7])))
    class Model:
        tokenizer=SimpleNamespace(encode=lambda *a,**k:SimpleNamespace(ids=[999]))
        def configure_experience(self,*args):pass
        async def continue_action_response(self,**kw):
            assert kw['prefix_token_ids']==[11,999]
            assert kw['prefix_target_logprobs']==[-1.,-2.]
            assert kw['max_new_tokens']==18
            actor.returned_budget.charge(2)
            return candidate
    model=Model();actor._llm=model;chat=SimpleNamespace(_model=model,messages=[])
    assert asyncio.run(actor._generate_action_candidate(chat,'state',3,current)) is candidate
    output=actor._candidate_output_tokens(candidate);actor._decode_ledger.charge(output,False)
    assert output==2 and actor.returned_budget.used==2 and actor._decode_ledger.proposal_tokens==2
    calls=[]
    async def score(model,prefix,response,offset=0):
        calls.append((prefix,response.completion_token_ids[offset:]))
        return [-.8,-.9] if response is candidate else [-1.1,-1.2]
    actor._density_score=score
    asyncio.run(actor._prepare_action_density(chat,'state',current,candidate))
    assert calls==[([101,102,11,999],[31,32]),([201,202,11,999],[21,22])]
    assert candidate.extra['target_logprobs']==[-1.,-2.,-.8,-.9]
    assert actor._action_density==pytest.approx(dict(p0_current=-.7,p0_proposed=-1.7,qm_current=-2.3,qm_proposed=-1.2))
