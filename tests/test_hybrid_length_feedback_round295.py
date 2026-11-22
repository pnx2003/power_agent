from types import SimpleNamespace
import pytest
from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent,CodeRecipeLLM
from power_agent.hybrid_length_feedback_round295 import HybridSamplingLLM,HybridLengthFeedbackAgent


@pytest.mark.asyncio
@pytest.mark.parametrize('mode,recovery,prior,parts,expected',[
 ('hybrid_full15',False,8191,[[77],[248069],[248046]],[(.6,0.),(1.,0.),(.6,0.)]),
 ('hybrid_full15',True,0,[[77,248069,248046]],[(1.,1.5)]),
 ('hybrid_thought15',True,0,[[77,248069],[248046]],[(1.,1.5),(.6,0.)]),
 ('hybrid_thought05',True,0,[[77,248069],[248046]],[(1.,.5),(.6,0.)]),
 ('hybrid_thought05',False,0,[[77,248069],[248046]],[(.6,0.),(.6,0.)]),
])
async def test_actual_stages_preserve_tokens_and_action_parameters(monkeypatch,mode,recovery,prior,parts,expected):
    model=object.__new__(HybridSamplingLLM);model.phase_existing_reply_ids=[99]*prior
    model.max_tokens=80000;model.returned_budget=SimpleNamespace(allowance=lambda x:x)
    model.stop_token_ids=[248046];model.phase_think_end_id=248069;model.hybrid_mode=mode;model.feedback_recovery=recovery
    model.recipe_records=[];model.phase_records=[];model.phase_emit=lambda record:None
    steps=iter(parts);seen=[]
    async def generate(self,prefix,cap,usage,temperature):
        seen.append((temperature,self.recipe_parameters['presence_penalty']));ids=next(steps)
        assert len(ids)<=cap
        return ids,[0.]*len(ids),[0.]*len(ids),ids[-1] in [248069,248046]
    monkeypatch.setattr(CodeRecipeLLM,'_generate_suffix_at_temperature',generate)
    ids,base,q,stopped=await model._generate_suffix_at_temperature([1,2]+model.phase_existing_reply_ids,10,None,.6)
    assert seen==expected and ids==sum(parts,[]) and len(ids)==len(base)==len(q)
    assert model.stop_token_ids==[248046] and stopped
    if prior:assert model.phase_records[0]['requested_tokens']==1


@pytest.mark.asyncio
async def test_original_error_signal_controls_only_next_reply(monkeypatch):
    def init(self,*args,**kwargs):self._llm=SimpleNamespace();self._event=lambda *a,**k:None
    monkeypatch.setattr(CodeRecipeAgent,'__init__',init)
    observations=iter(['New Terminal Output:\nTypeError: unsupported operand\n','New Terminal Output:\ncommand succeeded\n'])
    async def step(self,*args,**kwargs):return (next(observations),False,False)
    monkeypatch.setattr(CodeRecipeAgent,'_advance_turn_in_branch',step)
    agent=HybridLengthFeedbackAgent();turn=SimpleNamespace(sample_id=1)
    await agent._advance_turn_in_branch(turn,None,False);assert agent._llm.feedback_recovery
    await agent._advance_turn_in_branch(turn,None,False);assert not agent._llm.feedback_recovery
