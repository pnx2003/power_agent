"""Single-path recipe schedule from public screen deltas and parser feedback."""
from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent
from power_agent.screen_feedback_signal_round167 import ScreenFeedbackSignal


class ScreenFeedbackRecipeAgent(CodeRecipeAgent):
    def __init__(self, *args, experiment_arm='screen_feedback_recipe', **kwargs):
        if experiment_arm != 'screen_feedback_recipe':
            raise ValueError(experiment_arm)
        super().__init__(*args, experiment_arm='code_recipe', **kwargs)
        self.screen_feedback_signal = ScreenFeedbackSignal()
        self.screen_feedback_modes = []

    async def _advance_turn_in_branch(self, turn, session, pending_completion, **kwargs):
        result = await super()._advance_turn_in_branch(turn, session, pending_completion, **kwargs)
        if not getattr(self, '_publishing', False):
            params, recovery, delta = self.screen_feedback_signal.update(result[0])
            self._llm.recipe_parameters = params
            self._proposal_temperature = self._incumbent_temperature = params['temperature']
            self._llm.proposal_temperature = params['temperature']
            record = dict(sample_id=turn.sample_id, parameters=params, recovery=recovery, public_delta=delta)
            self.screen_feedback_modes.append(record)
            self._event('screen_feedback_mode', **record)
        return result

    async def run(self, instruction, environment, context):
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata['screen_feedback_round167'] = dict(
                modes=self.screen_feedback_modes, extra_forwards=0, alternate_paths=0,
                signal='New or changed public terminal lines, incremental output, and public parser error feedback.',
                task_success_guarantee=False)

    def version(self):
        return '2026.10.16-round167-public-screen-delta-recipe'
