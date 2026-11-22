import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from power_agent.guided_pairwise_action_transport import GuidedPairwiseActionTransport
from power_agent.safe_transport_action_mh import SafeActionBoundaryValueMH


def test_pair_critic_names_actual_guided_continuation_and_reversal_prefix():
    actor = object.__new__(GuidedPairwiseActionTransport)
    actor._task_instruction = 'task'
    actor._action_frozen_resources = {}
    actor._llm = SimpleNamespace(model_name='model', experience_guide='frozen training lesson')
    inputs = []
    actor._event = lambda event, **kw: inputs.append(kw['scoring_prompt'])
    a = SimpleNamespace(public_history=[], current_prompt='state', chosen_assistant={'content':'a'})
    b = SimpleNamespace(public_history=[], current_prompt='state', chosen_assistant={'content':'b'})
    first, pos, _ = actor._pair_prompt([a,b])
    second, reverse, _ = actor._pair_prompt([b,a])
    assert first == second and pos != reverse
    assert '"experience_in_actor_prompt": true' in first
    assert 'frozen training lesson' in first
    assert inputs == [first,second]


def test_full_response_proposal_preserves_guide_and_uses_no_density_echo():
    actor = object.__new__(GuidedPairwiseActionTransport)
    actor._llm = SimpleNamespace(experience_guide='fixed guide')
    actor._event = lambda *args, **kwargs: None
    seen = []
    async def generate(self, chat, prompt, seed, current=None):
        seen.append((self._llm.experience_guide,prompt,seed))
        return SimpleNamespace(extra={})
    with patch.object(SafeActionBoundaryValueMH,'_generate_action_candidate',generate):
        response = asyncio.run(actor._generate_action_candidate(None,'same prompt',123))
    asyncio.run(actor._prepare_action_density(None,None,None,response))
    assert seen == [('fixed guide','same prompt',123)]
    assert actor._llm.experience_guide == 'fixed guide'
    assert response.extra['reference_proposal_component'] == 'guided'
    assert actor._action_log_ratio(None,response,[.1,.9]) == 0.
