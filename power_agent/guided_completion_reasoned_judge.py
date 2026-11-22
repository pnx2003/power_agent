"""Frozen guided primary/proposal/future policy with a completion-gated reasoned judge."""
from power_agent.guided_pairwise_action_transport import GuidedPairwiseActionTransport
from power_agent.hard_guided_pairwise_action_transport import HardGuidedPairwiseActionTransport
from power_agent.policy_transport_reasoned_judge import PolicyTransportReasonedJudge


class GuidedCompletionReasonedJudge(PolicyTransportReasonedJudge):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._experience_use_guide=True

    def version(self):return '2026.10.11-research-guided-completion-reasoned-judge1'

    def _sampling_target(self):
        return 'frozen guided primary, full proposal and future policy; completion-gated hard ordinal selection with charged reasoned judge; no stationary Gibbs/neutral-invariance claim'

    async def _run_agent_loop(self,initial_prompt,chat,original_instruction=''):
        # Bypass the original-reference private-guide setup. The ordinary
        # guided loop selects and freezes the primary/future guide once.
        return await HardGuidedPairwiseActionTransport._run_agent_loop(self,initial_prompt,chat,original_instruction)

    async def _generate_action_candidate(self,chat,prompt,seed,current=None):
        # The guide is already in both native contexts and must remain there.
        return await GuidedPairwiseActionTransport._generate_action_candidate(self,chat,prompt,seed,current)

    async def _prepare_action_density(self,chat,prompt,current,proposed):
        return await GuidedPairwiseActionTransport._prepare_action_density(self,chat,prompt,current,proposed)
