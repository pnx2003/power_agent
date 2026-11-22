from types import SimpleNamespace
import pytest
from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent,CodeRecipeLLM
from power_agent.trajectory_sampling_round292 import UntruncatedRecoveryAgent,EarlyNativeThoughtAgent
import power_agent.prefix_length_thought_recipe_round252 as phase


@pytest.mark.asyncio
async def test_recovery_keeps_full_support_and_returns_to_native(monkeypatch):
    def init(self,*args,**kwargs):self._llm=SimpleNamespace();self._event=lambda *a,**k:None
    monkeypatch.setattr(CodeRecipeAgent,'__init__',init)
    observations=iter(['New Terminal Output:\nFAIL: List not found\n','New Terminal Output:\nlist created\n'])
    async def turn(self,*args,**kwargs):return (next(observations),False,False)
    monkeypatch.setattr(CodeRecipeAgent,'_advance_turn_in_branch',turn)
    agent=UntruncatedRecoveryAgent();t=SimpleNamespace(sample_id=1)
    await agent._advance_turn_in_branch(t,None,False)
    assert agent._llm.enable_code_recipe is False
    assert agent._llm.recipe_parameters==dict(temperature=1.,presence_penalty=1.5)
    assert agent.modes[-1]['parameters']['top_k']==-1 and agent.modes[-1]['parameters']['top_p']==1.
    await agent._advance_turn_in_branch(t,None,False)
    assert agent._llm.recipe_parameters['presence_penalty']==0.


@pytest.mark.asyncio
@pytest.mark.parametrize('boundary,prior,expected',[(2048,2047,[.6,1.,.6]),(0,0,[1.,.6])])
async def test_inherited_stages_switch_without_forcing_tokens(monkeypatch,boundary,prior,expected):
    monkeypatch.setattr(phase,'THINKING_BOUNDARY',boundary)
    model=object.__new__(phase.PrefixLengthThoughtLLM)
    model.phase_existing_reply_ids=[99]*prior;model.max_tokens=80000
    model.returned_budget=SimpleNamespace(allowance=lambda x:x)
    model.stop_token_ids=[248046];model.phase_think_end_id=248069;model.relax_long_thought=True
    model.recipe_records=[];model.phase_records=[];model.phase_emit=lambda record:None
    tokens=iter([[77],[248069],[248046]] if prior else [[248069],[248046]])
    actual=[]
    async def generate(self,prefix,cap,usage,temperature):
        actual.append(temperature);ids=next(tokens);return ids,[0.]*len(ids),[0.]*len(ids),ids[-1] in [248069,248046]
    monkeypatch.setattr(CodeRecipeLLM,'_generate_suffix_at_temperature',generate)
    ids,*_=await model._generate_suffix_at_temperature([1,2]+model.phase_existing_reply_ids,5,None,.6)
    assert actual==expected and ids==([77,248069,248046] if prior else [248069,248046])
