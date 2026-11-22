import math
import asyncio
import time
from types import SimpleNamespace
import pytest

from power_agent.value_guided_experience_mh import (
    ValueGuidedExperienceMH, normalized_success_score, value_prompt,
)
from power_agent.power_mh_kernel import log_mh_ratio


def test_value_mh_targets_reward_tilt_instead_of_likelihood_power():
    p=[.7,.2,.1];v=[.1,.4,.9];lam=4.
    target=[x*math.exp(lam*y) for x,y in zip(p,v)]
    target=[x/sum(target) for x in target]
    transition=[[0.]*3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            ratio=log_mh_ratio(1.,math.log(p[i])+lam*v[i],math.log(p[j])+lam*v[j],
                math.log(p[i]),math.log(p[j]),1.,1.)
            accepted=min(1.,math.exp(ratio))
            transition[i][j]+=p[j]*accepted
            transition[i][i]+=p[j]*(1-accepted)
    balance=max(abs(target[i]*transition[i][j]-target[j]*transition[j][i]) for i in range(3) for j in range(3))
    assert balance<1e-14
    # Actual-q correction cancels the original likelihood ratio for independence proposals.
    assert log_mh_ratio(1.,math.log(p[0])+lam*v[0],math.log(p[2])+lam*v[2],
        math.log(p[0]),math.log(p[2]),1.,1.)==pytest.approx(lam*(v[2]-v[0]))


def test_critic_value_is_bounded_and_handles_extreme_log_odds():
    assert normalized_success_score(-math.log(2),-math.log(2))==.5
    assert normalized_success_score(0.,-1000.)==1.
    assert normalized_success_score(-1000.,0.)==0.


def test_public_critic_prompt_depends_on_actual_tool_observations():
    t=SimpleNamespace(commands=[SimpleNamespace(keystrokes='python check.py')],
                      terminal_output='AssertionError: wrong output',complete=False)
    prompt=value_prompt('Write correct output','Frozen lesson',[t])
    assert 'AssertionError: wrong output' in prompt
    assert 'Frozen lesson' in prompt
    assert 'verifier_result' not in prompt


def test_alpha_one_score_retains_q_and_adds_public_potential(monkeypatch):
    from power_agent.practical_experience_mh import PracticalExperienceMH
    agent=object.__new__(ValueGuidedExperienceMH)
    agent._public_value_enabled=True;agent._public_value_lambda=4.
    agent._public_values={'public_state':.75}
    monkeypatch.setattr(agent,'_value_prompt',lambda state:'public_state')
    monkeypatch.setattr(PracticalExperienceMH,'_exact_scores',lambda self,state:(-10.,-10.))
    assert agent._exact_scores(None)==(-7.,-10.)


def test_requested_token_scores_charge_one_decode_per_prefix_and_cache():
    from power_agent.diagnostic_experience_power import ReturnedTokenBudget
    class Tokenizer:
        def encode(self,text,add_special_tokens=False):
            return SimpleNamespace(ids={'A':[7],'B':[8],'bad':[100],'good':[101]}[text])
    class Client:
        calls=0
        async def post(self,url,timeout,json):
            self.calls+=1
            assert json['input_ids']==[[100],[101]]
            assert json['token_ids_logprob']==[7,8]
            data=[dict(meta_info=dict(output_token_ids_logprobs=[[[a,7,None],[b,8,None]]],
                         prompt_tokens=1,completion_tokens=1,cached_tokens=0))
                  for a,b in [(-4.,-.1),(-.1,-4.)]]
            return SimpleNamespace(raise_for_status=lambda:None,json=lambda:data)
    agent=object.__new__(ValueGuidedExperienceMH)
    agent._public_value_enabled=True;agent._public_value_score_backend='next_token_ids'
    agent._public_values={};agent._critic_requests=0;agent._critic_wall_seconds=0.
    agent._critic_prompt_tokens=agent._critic_completion_tokens=0
    agent._proposal_spent_sec=0.;agent._aux_responses=[]
    agent._sampling_deadline=time.monotonic()+120
    client=Client();agent._llm=SimpleNamespace(tokenizer=Tokenizer(),_client=client,
        model_name='frozen-model',api_base='http://native')
    agent.returned_budget=ReturnedTokenBudget(10)
    agent._value_prompt=lambda state:state
    agent._require_sampling_budget=lambda boundary:None
    agent._event=lambda *args,**kwargs:None
    asyncio.run(agent._prepare_exact_comparison('bad','good'))
    assert agent._public_values['bad']<agent._public_values['good']
    assert agent.returned_budget.used==agent._critic_completion_tokens==2
    assert sum(r.usage.completion_tokens for r in agent._aux_responses)==2
    asyncio.run(agent._prepare_exact_comparison('bad','good'))
    assert client.calls==1 and agent.returned_budget.used==2
