"""Single-path sampling schedules fixed from public feedback before generation.

This operator spends no extra forward passes. Its mathematical guarantee is
only the local entropy/novelty-regularized variational objective, not success.
"""
import re

from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent


ERROR_LINE = re.compile(
    r'^(?:Traceback \(most recent call last\):|[\w.]+(?:Error|Exception):|'
    r'(?:bash|sh|/bin/(?:ba)?sh):.*(?:not found|syntax error)|'
    r'(?:ERROR|Error|error):|FAILED(?:\s|$)|FAIL(?:\s|$)|Segmentation fault)', re.MULTILINE)


def feedback_parameters(feedback):
    # Use the newest visible tool delta; an old traceback remaining on the
    # terminal screen must not turn every later action into recovery mode.
    latest = feedback.rsplit('New Terminal Output:', 1)[-1]
    recovery = bool(ERROR_LINE.search(latest))
    return dict(temperature=1. if recovery else .6, presence_penalty=1.5 if recovery else 0.), recovery


class FeedbackRecipeAgent(CodeRecipeAgent):
    def __init__(self, *args, experiment_arm='feedback_recipe', **kwargs):
        if experiment_arm not in ('feedback_recipe', 'general_recipe'):
            raise ValueError(experiment_arm)
        self.feedback_recipe_arm = experiment_arm
        self.feedback_recipe_states = []
        super().__init__(*args, experiment_arm='code_recipe', **kwargs)
        self._set_recipe(dict(temperature=1., presence_penalty=1.5) if experiment_arm == 'general_recipe'
                         else dict(temperature=.6, presence_penalty=0.))

    def _set_recipe(self, params):
        self._llm.recipe_parameters = dict(params)
        self._proposal_temperature = self._incumbent_temperature = params['temperature']
        self._llm.proposal_temperature = params['temperature']

    def _context_for_state(self, root_chat, root_prompt, turns):
        result = super()._context_for_state(root_chat, root_prompt, turns)
        feedback = turns[-1].terminal_output if turns else ''
        params, recovery = feedback_parameters(feedback)
        if self.feedback_recipe_arm == 'general_recipe':
            params = dict(temperature=1., presence_penalty=1.5)
        self._set_recipe(params)
        self.feedback_recipe_states.append(dict(turns=len(turns), recovery_trigger=recovery,
                                                parameters=params, source='latest_public_tool_delta_before_sampling'))
        return result

    async def run(self, instruction, environment, context):
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata['feedback_recipe_round161'] = dict(
                arm=self.feedback_recipe_arm, states=self.feedback_recipe_states,
                extra_forwards=0, alternate_paths=0, official_reward_read_online=False,
                policy='Coding recipe normally; general recipe on deterministic public error lines. Fixed before current sampling.',
                guarantee='Local regularized distribution only, no task-success theorem')

    def version(self):
        return '2026.10.16-round161-'+self.feedback_recipe_arm
