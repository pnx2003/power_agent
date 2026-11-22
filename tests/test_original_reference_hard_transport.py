import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from power_agent.guided_pairwise_action_transport import GuidedPairwiseActionTransport
from power_agent.original_reference_hard_transport import OriginalReferenceHardTransport


@pytest.mark.parametrize('fails',[False,True])
def test_experience_changes_only_proposal_context_and_restores_original(fails):
    actor=object.__new__(OriginalReferenceHardTransport)
    actor._proposal_guide=' frozen lesson'
    model=SimpleNamespace(experience_guide='')
    def configure(guide,alpha,beta):
        assert alpha==beta==1.
        model.experience_guide=guide
    model.configure_experience=configure
    chat=SimpleNamespace(_model=model)
    calls=[]
    async def generate(self,chat,prompt,seed,current=None):
        calls.append((model.experience_guide,prompt,seed))
        if fails:raise RuntimeError('native request failed')
        return SimpleNamespace(extra={})
    with patch.object(GuidedPairwiseActionTransport,'_generate_action_candidate',generate):
        if fails:
            with pytest.raises(RuntimeError):
                asyncio.run(actor._generate_action_candidate(chat,'original state',7))
        else:
            response=asyncio.run(actor._generate_action_candidate(chat,'original state',7))
            assert response.extra['reference_density_scope'].startswith('native guided proposal')
    assert calls==[(' frozen lesson','original state frozen lesson',7)]
    assert model.experience_guide==''


def test_no_search_control_and_noncompletion_gate_keep_original_response():
    actor=object.__new__(OriginalReferenceHardTransport)
    actor._event=lambda *args,**kw: None
    primary=SimpleNamespace(completion_token_ids=[1,2])
    actor._original_search_enabled=False
    assert asyncio.run(actor._select_action_response(None,None,'state',primary,False)) is primary
    actor._original_search_enabled=True;actor._completion_only=True
    actor._eligible_action=lambda response: ([],False)
    assert asyncio.run(actor._select_action_response(None,None,'state',primary,False)) is primary
