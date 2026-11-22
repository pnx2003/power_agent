import asyncio
from types import SimpleNamespace
from unittest.mock import patch
from power_agent.guided_pairwise_action_transport import GuidedPairwiseActionTransport
from power_agent.hard_guided_pairwise_action_transport import HardGuidedPairwiseActionTransport
from power_agent.guided_completion_reasoned_judge import GuidedCompletionReasonedJudge


def test_guided_candidate_preserves_primary_and_future_context():
    actor=object.__new__(GuidedCompletionReasonedJudge)
    chat=SimpleNamespace(_model=SimpleNamespace(experience_guide='frozen lesson'))
    calls=[]
    async def generate(self,chat,prompt,seed,current=None):
        calls.append((chat._model.experience_guide,prompt,seed));return SimpleNamespace(extra={})
    with patch.object(GuidedPairwiseActionTransport,'_generate_action_candidate',generate):
        asyncio.run(actor._generate_action_candidate(chat,'state',7))
    assert calls==[('frozen lesson','state',7)]
    assert chat._model.experience_guide=='frozen lesson'


def test_guided_loop_uses_the_existing_public_guide_setup():
    actor=object.__new__(GuidedCompletionReasonedJudge);calls=[]
    async def loop(self,prompt,chat,instruction):calls.append((prompt,chat,instruction));return 'done'
    with patch.object(HardGuidedPairwiseActionTransport,'_run_agent_loop',loop):
        assert asyncio.run(actor._run_agent_loop('state','chat','task'))=='done'
    assert calls==[('state','chat','task')]
