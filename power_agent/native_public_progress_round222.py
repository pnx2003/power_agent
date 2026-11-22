"""Native sampling with public errors and repeated action/output recovery."""
from collections import Counter

from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent
from power_agent.native_screen_feedback_recipe_round210 import native_feedback_profile
from power_agent.screen_feedback_signal_round167 import ScreenFeedbackSignal


class NativePublicProgressAgent(CodeRecipeAgent):
    def __init__(self, *args, experiment_arm='native_public_progress', **kwargs):
        if experiment_arm != 'native_public_progress':
            raise ValueError(experiment_arm)
        super().__init__(*args, experiment_arm='native_stats', **kwargs)
        self.public_error_signal = ScreenFeedbackSignal()
        self.public_action_counts = Counter()
        self.public_progress_modes = []

    async def _advance_turn_in_branch(self, turn, session, pending_completion, **kwargs):
        result = await super()._advance_turn_in_branch(turn, session, pending_completion, **kwargs)
        if not getattr(self, '_publishing', False):
            _, public_error, delta = self.public_error_signal.update(result[0])
            occurrences = 0
            if (kwargs.get('record_transition', True) and session is self._incumbent_session
                    and not turn.timeout_occurred and not turn.complete):
                commands = tuple(c.keystrokes for c in turn.commands if c.keystrokes.strip())
                if commands:
                    key = (commands, turn.terminal_output)
                    self.public_action_counts[key] += 1
                    occurrences = self.public_action_counts[key]
            repeated_action = occurrences >= 2
            recovery = public_error or repeated_action
            profile = native_feedback_profile(recovery)
            self._llm.enable_code_recipe = recovery
            self._llm.recipe_parameters = {k:profile[k] for k in ['temperature', 'presence_penalty']}
            self._llm.proposal_temperature = 1.
            self._proposal_temperature = self._incumbent_temperature = 1.
            record = dict(sample_id=turn.sample_id, public_error=public_error,
                repeated_action=repeated_action, identical_action_output_occurrences=occurrences,
                recovery=recovery, parameters=profile, public_delta=delta)
            self.public_progress_modes.append(record)
            self._event('native_public_progress_mode', **record)
        return result

    async def run(self, instruction, environment, context):
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata['code_recipe_round157'].update(
                arm='native_public_progress', parameters_are_final_state=False,
                parameters_vary_by_public_feedback=True, temperature=1.,
                top_p=None, top_k=None, presence_penalty=None)
            context.metadata['native_public_progress_round222'] = dict(
                modes=self.public_progress_modes,
                default=native_feedback_profile(False), recovery=native_feedback_profile(True),
                repeated_action_threshold=2,
                signal='Frozen167 public errors or repeated nonempty command tuple with exact terminal output.',
                original_repeated_action_stop_unchanged=True,
                extra_forwards=0, alternate_paths=0, critic_calls=0,
                task_gain_proven=False, whole_trajectory_RL_distribution_claim=False)

    def version(self):
        return '2026.10.17-round222-native-public-error-or-repeated-action'
