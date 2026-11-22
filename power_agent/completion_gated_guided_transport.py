"""Spend one guided pair comparison only on a primary completion declaration."""
from power_agent.hard_guided_pairwise_action_transport import HardGuidedPairwiseActionTransport


class CompletionGatedGuidedTransport(HardGuidedPairwiseActionTransport):
    def version(self):
        return '2026.10.11-research-completion-gated-guided1'

    def _sampling_target(self):
        return 'one guided ordinal choice only after a primary completion declaration; sample-dependent gate, no neutral-invariance or stationary-posterior claim'

    async def _select_action_response(self, state, chat, prompt, current, pending):
        action = self._eligible_action(current)
        if action is not None and not action[1]:
            self._event('completion_gate_closed',
                response_tokens=len(current.completion_token_ids),
                proposal_generated_tokens=0, critic_requests=0,
                gate_observes_current_response=True,
                reason='primary_response_does_not_declare_task_complete')
            return current
        return await super()._select_action_response(state, chat, prompt, current, pending)
