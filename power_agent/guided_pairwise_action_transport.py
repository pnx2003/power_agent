"""Experience-guided reference and full-response proposal share their density."""
import math

from power_agent.context_delayed_action_mh import ContextDelayedActionMH
from power_agent.pairwise_action_transport import PairwiseActionTransport, canonical_preference_prompt
from power_agent.safe_transport_action_mh import SafeActionBoundaryValueMH


class GuidedPairwiseActionTransport(SafeActionBoundaryValueMH):
    def __init__(self, *args, pair_preference_scale=1., **kwargs):
        self._pair_preference_scale = float(pair_preference_scale)
        if not math.isfinite(self._pair_preference_scale) or self._pair_preference_scale < 0:
            raise ValueError('pair preference scale must be finite and nonnegative')
        kwargs.update(experience_use_guide=True, public_value_lambda=self._pair_preference_scale)
        super().__init__(*args, **kwargs)
        self._pair_values = [.5,.5]
        self._pair_log_odds = 0.
        self._density_requests = 0
        self._action_overhead_tokens = 2

    def version(self):
        return '2026.10.11-research-guided-pairwise-transport2-pair-input-recording'

    def _sampling_target(self):
        return 'one full-response ordinal update from frozen experience-guided policy; identical proposal/reference densities cancel; no general scalar posterior claim'

    _action_value_state = ContextDelayedActionMH._action_value_state
    _action_comparison_values = PairwiseActionTransport._action_comparison_values
    _prepare_action_comparison = PairwiseActionTransport._prepare_action_comparison
    _pair_preference_log_ratio = PairwiseActionTransport._pair_preference_log_ratio
    _pair_ratio_semantics = PairwiseActionTransport._pair_ratio_semantics

    def _pair_prompt(self, states):
        result = canonical_preference_prompt(self._task_instruction, *states,
            self._action_frozen_resources, self._llm.model_name,
            experience_guide=self._llm.experience_guide)
        self._event('guided_pair_scoring_input', scoring_prompt=result[0],
            canonical_proposed_position=result[1], identical_assistant_messages=result[2],
            purpose='Offline comparison replay; no counterfactual outcome label.')
        return result

    def _value_prompt(self, state):
        return state.pair_preference_prompt

    async def _generate_action_candidate(self, chat, prompt, seed, current=None):
        # Same guided context, T=1, independent full assistant response. The
        # shorter cap protects incomplete/long candidates on both sides.
        response = await super()._generate_action_candidate(chat, prompt, seed, current)
        response.extra['reference_proposal_component'] = 'guided'
        return response

    async def _prepare_action_density(self, chat, prompt, current, proposed):
        # p_g(y) q_g(x) / [p_g(x) q_g(y)] = 1. No cross-context echoes.
        self._event('guided_reference_density_cancellation',
            reference='frozen_guided_policy', proposal='same_frozen_guided_policy',
            density_requests=0, reasoning_anchor_tokens=0)

    def _action_log_ratio(self, current, proposed, values):
        return 0.
