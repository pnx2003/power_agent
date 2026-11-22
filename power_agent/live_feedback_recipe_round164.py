"""Refresh the sampling policy after every real tool transition."""
from power_agent.feedback_recipe_round161 import FeedbackRecipeAgent, feedback_parameters


class LiveFeedbackRecipeAgent(FeedbackRecipeAgent):
    async def _advance_turn_in_branch(self, turn, session, pending_completion, **kwargs):
        result = await super()._advance_turn_in_branch(turn, session, pending_completion, **kwargs)
        prompt, pending, terminal = result
        params, recovery = feedback_parameters(prompt)
        self._set_recipe(params)
        self.feedback_recipe_states.append(dict(
            sample_id=turn.sample_id, recovery_trigger=recovery, parameters=params,
            source='actual_public_next_prompt_after_each_tool_transition'))
        return result

    def version(self):
        return '2026.10.16-round164-live-public-feedback-recipe'
