"""Reuse guided reasoning; compare independent continuations of that prefix."""
from power_agent.hard_guided_pairwise_action_transport import HardGuidedPairwiseActionTransport


class AnchoredHardGuidedTransport(HardGuidedPairwiseActionTransport):
    def version(self):
        return '2026.10.11-research-anchored-hard-guided1'

    def _sampling_target(self):
        return 'one guided conditional ordinal selection after retained guided reasoning; no mixing across reasoning prefixes or general scalar posterior claim'

    def _reasoning_anchor(self, response):
        close = self._llm.tokenizer.encode('</think>', add_special_tokens=False).ids
        assert len(close) == 1
        try:
            return response.completion_token_ids.index(close[0])+1
        except ValueError:
            return 0

    def _candidate_output_tokens(self, response):
        return len(response.completion_token_ids)-(response.extra.get('context_budget') or {}).get('continuation_prefix_tokens', 0)

    async def _generate_action_candidate(self, chat, prompt, seed, current=None):
        anchor = self._reasoning_anchor(current)
        ids = current.completion_token_ids[:anchor]
        scores = current.extra['target_logprobs'][:anchor]
        response = await chat._model.continue_action_response(
            prompt=prompt, message_history=chat.messages, prefix_token_ids=ids,
            prefix_base_logprobs=scores, prefix_proposal_logprobs=scores,
            prefix_target_logprobs=scores, max_new_tokens=self._action_domain_limit-anchor,
            sampling_temperature=1., seed=seed)
        response.extra.update(reference_proposal_component='guided',
            reference_reasoning_anchor_tokens=anchor,
            reference_density_scope='suffix conditioned on retained guided reasoning')
        self._event('guided_reasoning_reuse', retained_reasoning_tokens=anchor,
            candidate_generated_tokens=self._candidate_output_tokens(response),
            full_candidate_response_tokens=len(response.completion_token_ids),
            guide_preserved=True, candidate_tools_executed=0)
        return response

    async def _prepare_action_density(self, chat, prompt, current, proposed):
        self._event('guided_reference_density_cancellation',
            reference='guided_suffix_given_retained_guided_reasoning',
            proposal='same_guided_suffix_given_retained_guided_reasoning',
            density_requests=0,
            reasoning_anchor_tokens=proposed.extra['reference_reasoning_anchor_tokens'])
