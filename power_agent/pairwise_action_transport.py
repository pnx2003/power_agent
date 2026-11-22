"""One-proposal ordinal policy transport; no universal posterior target claim."""
import json
import math
from types import SimpleNamespace

from power_agent.context_delayed_action_mh import ContextDelayedActionMH
from power_agent.component_reference_action_mh import component_acceptance_ratio


def canonical_preference_prompt(task, first, second, resources, model, *, experience_guide=None):
    messages = [first.chosen_assistant, second.chosen_assistant]
    keys = [json.dumps(message, sort_keys=True, ensure_ascii=False) for message in messages]
    order = sorted(range(2), key=lambda index: keys[index])
    payload = dict(task=task, public_actor_history_before_decision=first.public_history,
        current_user_input=first.current_prompt,
        candidate_A_assistant_message_if_selected=messages[order[0]],
        candidate_B_assistant_message_if_selected=messages[order[1]],
        resources_frozen_before_candidate_generation=resources,
        future_policy=dict(model=model, temperature=1., experience_in_actor_prompt=bool(experience_guide), MH=False),
        action_execution_status='Neither candidate has executed. Only one would be committed and executed.')
    if experience_guide is not None:
        payload['frozen_experience_in_future_actor_context'] = experience_guide
    prompt = ('<|im_start|>system\nCompare two proposed terminal agent responses. '
        'Choose the response with the HIGHER probability of satisfying ALL original '
        'task requirements after committing its assistant message, executing its '
        'commands, and continuing with the original policy under the remaining '
        'resources. Compare eventual success, not writing style or confidence. '
        'Neither response has executed. Plans, commands and completion claims are '
        'intentions, not observed results. Choose A for candidate A or B for '
        'candidate B. Output only A or B.\n<|im_end|>\n<|im_start|>user\n'
        +json.dumps(payload, ensure_ascii=False)
        +'\n<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n')
    return prompt, order.index(1), keys[0] == keys[1]


class PairwiseActionTransport(ContextDelayedActionMH):
    def __init__(self, *args, pair_preference_scale=1., **kwargs):
        self._pair_preference_scale = float(pair_preference_scale)
        if not math.isfinite(self._pair_preference_scale) or self._pair_preference_scale < 0:
            raise ValueError('pair preference scale must be finite and nonnegative')
        kwargs['public_value_lambda'] = self._pair_preference_scale
        super().__init__(*args, **kwargs)
        self._pair_values = [.5, .5]
        self._pair_log_odds = 0.

    def version(self):
        return '2026.10.11-research-pairwise-action-transport1'

    def _sampling_target(self):
        return 'one-proposal original-policy ordinal transport with reciprocal preference and density factors; no general scalar-potential posterior claim'

    def _value_prompt(self, state):
        if hasattr(state, 'pair_preference_prompt'):
            return state.pair_preference_prompt
        return super()._value_prompt(state)

    def _action_comparison_values(self, states):
        # These are complementary pair preferences, NOT success probabilities.
        return list(self._pair_values)

    def _pair_prompt(self, states):
        return canonical_preference_prompt(self._task_instruction, *states,
            self._action_frozen_resources, self._llm.model_name)

    def _pair_preference_log_ratio(self, probability):
        return self._pair_preference_scale*(math.log(probability)-math.log1p(-probability))

    def _pair_ratio_semantics(self):
        return 'scaled relative preference log odds'

    async def _prepare_action_comparison(self, chat, prompt, current, proposed, states):
        self._delayed_stage1_passed = False
        pair_prompt, proposed_position, identical = self._pair_prompt(states)
        if identical:
            p_proposed = .5
        else:
            pair_state = SimpleNamespace(pair_preference_prompt=pair_prompt)
            await self._prepare_exact_comparison(pair_state, pair_state)
            p_a = self._public_values[pair_prompt]
            p_proposed = p_a if proposed_position == 0 else 1-p_a
        self._pair_values = [1-p_proposed, p_proposed]
        clipped = min(1-1e-12, max(1e-12, p_proposed))
        self._pair_log_odds = self._pair_preference_log_ratio(clipped)
        self._delayed_stage1_log_ratio = self._pair_log_odds
        self._delayed_stage1_log_uniform = math.log(max(self._rng.random(), 1e-300))
        passed = self._delayed_stage1_log_uniform < min(0., self._pair_log_odds)
        self._event('pair_preference_comparison', proposed_preference=p_proposed,
            canonical_proposed_position=proposed_position, preference_scale=self._pair_preference_scale,
            reciprocal_log_odds=self._pair_log_odds, passed=passed,
            acceptance_ratio_semantics=self._pair_ratio_semantics(),
            score_semantics='relative preference, not terminal success probability',
            global_scalar_potential_assumed=False, identical_assistant_messages=identical,
            component=proposed.extra['reference_proposal_component'])
        if not passed:
            return False
        await self._prepare_action_density(chat, prompt, current, proposed)
        self._delayed_stage1_passed = True
        return True

    def _action_log_ratio(self, current, proposed, values):
        correction = component_acceptance_ratio(**self._action_density,
            potential_current=0., potential_proposed=0.,
            component=proposed.extra['reference_proposal_component'])
        if not self._delayed_stage1_passed:
            # Synthetic density diagnostic before the actual pair comparison.
            a, b = [max(1e-12, v) for v in values]
            return correction+self._pair_preference_scale*(math.log(b)-math.log(a))
        self._event('pair_preference_density_correction', log_acceptance_ratio=correction,
            preference_log_odds=self._pair_log_odds,
            component=proposed.extra['reference_proposal_component'])
        return correction
