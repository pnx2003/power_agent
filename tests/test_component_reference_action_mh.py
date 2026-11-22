import asyncio
import math
from types import SimpleNamespace

import pytest

from power_agent.component_reference_action_mh import (
    ComponentReferenceActionMH,OneTokenPrefillLLM,component_acceptance_ratio,
)
from power_agent.experience_sampling_ablation import SamplingComputeLLM
from research.sampling.power_sampling import _Usage


def test_component_mixture_balance_and_neutral_original_invariance():
    p=[.2,.3,.5];m=[.6,.35,.05];h=[1.,3.,2.];weight=.5
    pi=[a*b for a,b in zip(p,h)]
    matrix=[[0.]*3 for _ in p]
    for i in range(3):
        for j in range(3):
            if i==j:continue
            for component,w,q in [('original',1-weight,p),('memory',weight,m)]:
                logratio=component_acceptance_ratio(math.log(p[i]),math.log(p[j]),
                    math.log(m[i]),math.log(m[j]),math.log(h[i]),math.log(h[j]),component)
                matrix[i][j]+=w*q[j]*math.exp(min(0.,logratio))
        matrix[i][i]=1-sum(matrix[i])
    for i in range(3):
        for j in range(3):assert pi[i]*matrix[i][j]==pytest.approx(pi[j]*matrix[j][i])
    for i in range(3):
        for j in range(3):
            original=component_acceptance_ratio(math.log(p[i]),math.log(p[j]),
                math.log(m[i]),math.log(m[j]),0.,0.,'original')
            assert original==0.


def test_original_component_skips_all_cross_density_requests():
    actor=object.__new__(ComponentReferenceActionMH);actor._proposal_guide='experience'
    current=SimpleNamespace(completion_token_ids=[11,999,21],extra=dict(target_logprobs=[-1.,-2.,-.3]))
    proposed=SimpleNamespace(extra=dict(reference_proposal_component='original',
        reference_reasoning_anchor_tokens=2,target_logprobs=[-1.,-2.,-.7]))
    async def forbidden(*args,**kwargs):raise AssertionError('Original component must not echo-score')
    actor._density_score=forbidden
    asyncio.run(actor._prepare_action_density(SimpleNamespace(_model=object()),'prompt',current,proposed))
    assert actor._action_density==pytest.approx(dict(p0_current=-.3,p0_proposed=-.7,qm_current=-.3,qm_proposed=-.7))


def test_memory_component_keeps_both_suffix_cross_scores():
    actor=object.__new__(ComponentReferenceActionMH)
    actor._proposal_guide='experience';actor._experience_proposal_weight=.5
    current=SimpleNamespace(completion_token_ids=[11,999,21],prompt_token_ids=[101,102],
        extra=dict(target_logprobs=[-1.,-2.,-.3]))
    proposed=SimpleNamespace(completion_token_ids=[11,999,31],prompt_token_ids=[201,202,11,999],
        extra=dict(reference_proposal_component='memory',reference_reasoning_anchor_tokens=2,
            dual_logprobs=dict(proposal_logprobs=[-1.,-2.,-.6])))
    calls=[]
    async def score(model,prefix,response,offset=0):
        calls.append((prefix,response.completion_token_ids[offset:]))
        return [-.8] if response is proposed else [-1.1]
    actor._density_score=score
    asyncio.run(actor._prepare_action_density(SimpleNamespace(_model=object()),'prompt',current,proposed))
    assert calls==[([101,102,11,999],[31]),([201,202,11,999],[21])]
    assert actor._action_density==pytest.approx(dict(p0_current=-.3,p0_proposed=-.8,qm_current=-1.1,qm_proposed=-.6))


def test_one_token_echo_uses_input_density_and_charges_auxiliary_output(monkeypatch):
    payloads=[]
    async def post(self,payload):
        payloads.append(payload)
        return dict(meta_info=dict(prompt_tokens=4,completion_tokens=1,cached_tokens=0,
            input_token_logprobs=[[None,102],[-.2,21],[-.3,22]],
            output_token_logprobs=[[-5.,99]]))
    monkeypatch.setattr(SamplingComputeLLM,'_post_generate',post)
    llm=object.__new__(OneTokenPrefillLLM);llm.cut_strategy='uniform';usage=_Usage()
    scores,_=asyncio.run(llm._score_under_base([101,102],[21,22],usage))
    assert payloads[0]['sampling_params']['max_new_tokens']==1
    assert payloads[0]['input_ids']==[101,102,21,22]
    assert scores==[-.2,-.3] and usage.completion_tokens==1
    assert usage.prompt_tokens==4
