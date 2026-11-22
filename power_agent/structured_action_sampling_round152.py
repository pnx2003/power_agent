"""Natural thinking, then native grammar-constrained action JSON at T=1."""
import json
import math

from power_agent.full_action_semantic_sampling_round84 import FullActionSemanticLLM, FullActionSemanticTB21Agent


ACTION_SCHEMA = dict(
    type='object',
    properties=dict(
        analysis=dict(type='string'),
        plan=dict(type='string'),
        commands=dict(type='array', items=dict(
            type='object', properties=dict(keystrokes=dict(type='string'), duration=dict(type='number')),
            required=['keystrokes', 'duration'], additionalProperties=False)),
        task_complete=dict(type='boolean')),
    required=['analysis', 'plan', 'commands'],
    additionalProperties=False)


class StructuredActionLLM(FullActionSemanticLLM):
    def __init__(self, *args, **kwargs):
        kwargs.update(direct_action_mode=False, action_prefill_mode=False, full_action_mh=False,
                      sglang_dual_logprobs=False)
        super().__init__(*args, **kwargs)

    async def _post_generate(self, payload):
        if payload['sampling_params']['max_new_tokens'] > 0:
            payload = dict(payload, require_reasoning=True,
                           sampling_params=dict(payload['sampling_params'], json_schema=json.dumps(ACTION_SCHEMA)))
        return await super()._post_generate(payload)

    async def continue_action_response(self, **kwargs):
        if not math.isclose(kwargs['sampling_temperature'], 1.):
            raise ValueError('Structured action reference is the grammar-masked T1 policy')
        if kwargs['prefix_token_ids']:
            raise ValueError('This grammar pilot supports fresh complete native replies, not restarting a grammar over an existing output prefix')
        response = await super().continue_action_response(**kwargs)
        # The sampler normalizes AFTER the grammar mask. Its returned base
        # density is a constrained T1 reference, not the unrestricted model.
        response.extra['dual_logprobs']['base_logprob_source'] = 'grammar_masked_T1_reference'
        response.extra['structured_action_round152'] = dict(
            require_reasoning=True, schema_after_natural_thinking_close=True,
            probability_scope='Native T1 normalized over grammar-permitted tokens; no unconstrained model density claim')
        return response


class StructuredActionAgent(FullActionSemanticTB21Agent):
    LLM_CLASS = StructuredActionLLM

    def __init__(self, *args, experiment_arm='structured_action', **kwargs):
        if experiment_arm != 'structured_action':
            raise ValueError(experiment_arm)
        super().__init__(*args, experiment_arm='base80k', **kwargs)

    async def run(self, instruction, environment, context):
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata['structured_action_round152'] = dict(
                arm='structured_action', schema=ACTION_SCHEMA, require_reasoning=True,
                natural_thinking=True, original_reply_cap=self._llm.max_tokens,
                critic_calls=0, alternative_student_continuations=0, official_grade_used_online=False,
                density='grammar_masked_T1_reference',
                scope='Grammar guarantees syntactic admissibility of completed action JSON, not task success or termination before the original deadline')

    def version(self):
        return '2026.10.16-round152-native-thinking-structured-action'
