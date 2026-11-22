"""Keep one continuation and change its next chunk's recipe on a thought loop."""
from collections import Counter

from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent, CodeRecipeLLM


def thought_loop_parameters(generated_ids, think_end_id):
    """A fixed, prospective rule over the current reply's own token prefix."""
    if think_end_id in generated_ids:
        return dict(temperature=.6, presence_penalty=0.), 0
    tail = generated_ids[-512:]
    counts = Counter(tuple(tail[i:i+8]) for i in range(len(tail)-7))
    repeats = max(counts.values(), default=0)
    recovery = repeats >= 8
    return dict(temperature=1. if recovery else .6,
                presence_penalty=1.5 if recovery else 0.), repeats


class LoopAwareRecipeLLM(CodeRecipeLLM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loop_intervention_enabled = True
        self.loop_chunk_size = 1024
        self.loop_think_end_id = self.base_tokenizer.token_to_id('</think>')
        self.loop_decisions = []
        self.loop_reply_serial = 0
        self.loop_existing_reply_ids = []
        self.loop_emit = lambda record: None

    async def _generate_suffix_at_temperature(self, prefix_ids, max_new_tokens, usage, temperature):
        if temperature != .6:
            raise ValueError('The outer coding policy starts each reply at T=.6')
        prior = list(getattr(self, 'loop_existing_reply_ids', []))
        cap = min(self.returned_budget.allowance(max_new_tokens),
                  getattr(self, 'max_tokens', 80000)-len(prior))
        self.loop_reply_serial = getattr(self, 'loop_reply_serial', 0)+1
        chunk_serial = 0
        generated, target, proposal = [], [], []
        stopped = False
        while len(generated) < cap and not stopped:
            chunk_serial += 1
            params, repeats = thought_loop_parameters(prior+generated, self.loop_think_end_id)
            if not self.loop_intervention_enabled:
                params = dict(temperature=.6, presence_penalty=0.)
            self.recipe_parameters = params
            record = dict(reply_serial=self.loop_reply_serial, chunk_serial=chunk_serial,
                          recipe_generation=len(self.recipe_records)+1,
                          reply_tokens_before=len(prior)+len(generated),
                          continuation_prefix_tokens=len(prior), parameters=dict(params),
                          max_recent_8gram_count=repeats,
                          intervention=self.loop_intervention_enabled and repeats >= 8,
                          chunk_size=min(self.loop_chunk_size, cap-len(generated)))
            self.loop_decisions.append(record)
            self.loop_emit(record)
            ids, base, q, stopped = await super()._generate_suffix_at_temperature(
                list(prefix_ids)+generated, record['chunk_size'], usage, params['temperature'])
            if not ids and not stopped:
                raise RuntimeError('The sequential continuation returned no tokens')
            generated.extend(ids)
            target.extend(base)
            proposal.extend(q)
        # The parent records each actual request. Publish the complete single
        # continuation's scores to the exact-token caller, not just its tail.
        self._last_experience_scores = dict(new_target_logprobs=list(target),
            new_memory_logprobs=list(target), new_original_logprobs=None,
            original_score_requested=False, memory_score_source='actual prefix-adaptive chunk recipe',
            same_context_rescore_eliminated=True)
        return generated, target, proposal, stopped

    async def continue_action_response(self, **kwargs):
        self.loop_existing_reply_ids = list(kwargs['prefix_token_ids'])
        try:
            return await super().continue_action_response(**kwargs)
        finally:
            self.loop_existing_reply_ids = []


class LoopAwareRecipeAgent(CodeRecipeAgent):
    LLM_CLASS = LoopAwareRecipeLLM

    def __init__(self, *args, experiment_arm='loop_aware_recipe', **kwargs):
        if experiment_arm not in ('loop_aware_recipe', 'chunked_code_recipe'):
            raise ValueError(experiment_arm)
        self.loop_recipe_arm = experiment_arm
        super().__init__(*args, experiment_arm='code_recipe', **kwargs)
        self._llm.loop_intervention_enabled = experiment_arm == 'loop_aware_recipe'

    async def run(self, instruction, environment, context):
        self._llm.loop_emit = lambda record: self._event('thought_loop_recipe', **record)
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata['code_recipe_round157'].update(
                arm=self.loop_recipe_arm, temperature=None, presence_penalty=None,
                parameters_are_final_state=False, parameters_vary_per_chunk=True)
            context.metadata['loop_recipe_round183'] = dict(
                arm=self.loop_recipe_arm, decisions=self._llm.loop_decisions,
                chunk_size=self._llm.loop_chunk_size, reply_cap=self._llm.max_tokens,
                discarded_generated_tokens=0, alternate_paths=0, critic_calls=0,
                density='same-forward actual recipe at each chunk, aggregated over the reply',
                presence_scope='SGLang output-token presence state restarts at each chunk request',
                repeated_prefix_cost='Every physical chunk request is recorded and charged',
                task_gain_proven=False)

    def version(self):
        return '2026.10.16-round183-'+self.loop_recipe_arm
