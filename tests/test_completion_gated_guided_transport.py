import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from power_agent.completion_gated_guided_transport import CompletionGatedGuidedTransport
from power_agent.hard_guided_pairwise_action_transport import HardGuidedPairwiseActionTransport


def test_noncompletion_generates_no_candidate_and_preserves_primary():
    actor = object.__new__(CompletionGatedGuidedTransport)
    actor._eligible_action = lambda response: ([],False)
    records = []
    actor._event = lambda event, **kw: records.append((event,kw))
    primary = SimpleNamespace(completion_token_ids=[1,2])
    async def forbidden(*args,**kwargs):
        raise AssertionError('noncompletion must consume no candidate or judge call')
    with patch.object(HardGuidedPairwiseActionTransport,'_select_action_response',forbidden):
        assert asyncio.run(actor._select_action_response(None,None,'state',primary,False)) is primary
    assert records[0][0]=='completion_gate_closed'
    assert records[0][1]['critic_requests']==records[0][1]['proposal_generated_tokens']==0


def test_completion_and_protected_responses_use_existing_selection_path():
    actor = object.__new__(CompletionGatedGuidedTransport)
    primary = SimpleNamespace(completion_token_ids=[1,2])
    selected = object()
    calls=[]
    async def existing(self,state,chat,prompt,current,pending):
        calls.append((current,pending))
        return selected
    with patch.object(HardGuidedPairwiseActionTransport,'_select_action_response',existing):
        for action in [([],True),None]:
            actor._eligible_action=lambda response: action
            assert asyncio.run(actor._select_action_response(None,None,'state',primary,False)) is selected
    assert calls==[(primary,False),(primary,False)]
