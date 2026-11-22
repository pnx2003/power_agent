"""Keep unrestricted native sampling except immediately after public errors."""
from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent
from power_agent.screen_feedback_signal_round167 import ScreenFeedbackSignal


def native_feedback_profile(recovery):
    return dict(temperature=1., presence_penalty=1.5 if recovery else 0.,
                top_p=.95 if recovery else 1., top_k=20 if recovery else -1)


class NativeScreenFeedbackAgent(CodeRecipeAgent):
    def __init__(self, *args, experiment_arm='native_screen_feedback_recipe', **kwargs):
        if experiment_arm != 'native_screen_feedback_recipe':
            raise ValueError(experiment_arm)
        super().__init__(*args, experiment_arm='native_stats', **kwargs)
        self.screen_feedback_signal = ScreenFeedbackSignal()
        self.native_feedback_modes = []

    async def _advance_turn_in_branch(self, turn, session, pending_completion, **kwargs):
        result = await super()._advance_turn_in_branch(turn, session, pending_completion, **kwargs)
        if not getattr(self, '_publishing', False):
            _, recovery, delta = self.screen_feedback_signal.update(result[0])
            profile = native_feedback_profile(recovery)
            self._llm.enable_code_recipe = recovery
            self._llm.recipe_parameters = {k: profile[k] for k in ['temperature', 'presence_penalty']}
            self._llm.proposal_temperature = 1.
            self._proposal_temperature = self._incumbent_temperature = 1.
            record = dict(sample_id=turn.sample_id, recovery=recovery, parameters=profile, public_delta=delta)
            self.native_feedback_modes.append(record)
            self._event('native_screen_feedback_mode', **record)
        return result

    async def run(self, instruction, environment, context):
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata['code_recipe_round157'].update(
                arm='native_screen_feedback_recipe', parameters_are_final_state=False,
                parameters_vary_by_public_feedback=True, temperature=1.,
                top_p=None, top_k=None, presence_penalty=None)
            context.metadata['native_screen_feedback_round210'] = dict(
                modes=self.native_feedback_modes,
                default=native_feedback_profile(False), recovery=native_feedback_profile(True),
                source='Frozen167 new public pane/incremental/parser-error signal.',
                extra_forwards=0, alternate_paths=0, critic_calls=0,
                reference='Actual per-request raw native or post-filter recovery distribution.',
                task_gain_proven=False, whole_trajectory_RL_distribution_claim=False)

    def version(self):
        return '2026.10.17-round210-native-default-public-screen-feedback'
