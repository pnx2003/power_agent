"""One trajectory: earlier support-collapse escape, with the 8192 fallback."""
import math

from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent, CodeRecipeLLM, retained_mass
from power_agent.phase_recipe_round188 import PhaseRecipeLLM

CHUNK_TOKENS = 1024
SINGLETON_TOKENS = 256
LENGTH_BOUNDARY = 8192


def singleton_boundary(length, tail):
    return (length > 0 and length % CHUNK_TOKENS == 0
            and len(tail) == SINGLETON_TOKENS and all(c == 1 for c in tail))


class SingletonLengthThoughtLLM(PhaseRecipeLLM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.early_singleton_enabled = True
        self._reset_support([])

    def _reset_support(self, context, prior=()):
        self.support_context_ids = list(context)
        self.support_reply_ids = list(prior)
        self.support_tail = []
        self.support_trigger = None
        self.support_trigger_at = None

    def prime_code_prefix(self, context_ids, raw, tops):
        """Restore a fixed diagnostic checkpoint from its actual Code telemetry.

        No token is generated here. The saved prefix must precede the first
        intervention of this policy; an arbitrary open prefix cannot supply
        invented singleton history.
        """
        if len(raw) != len(tops):
            raise ValueError('Saved token and support telemetry lengths differ')
        self._reset_support(context_ids)
        for row, top in zip(raw, tops, strict=True):
            n = len(self.support_reply_ids)
            if n >= LENGTH_BOUNDARY or (self.early_singleton_enabled
                    and singleton_boundary(n, self.support_tail)):
                raise ValueError('Saved Code prefix extends beyond its first intervention')
            token = int(row[1])
            if token == self.phase_think_end_id or token in self.stop_token_ids:
                raise ValueError('Diagnostic checkpoint must be an open thinking prefix')
            _, count = retained_mass(top)
            if token not in {int(t[1]) for t in top[:count]}:
                raise ValueError('Saved token is outside actual Code support')
            self.support_reply_ids.append(token)
            self.support_tail = (self.support_tail + [count])[-SINGLETON_TOKENS:]
        return list(self.support_reply_ids)

    async def _generate_suffix_at_temperature(self, prefix_ids, max_new_tokens, usage, temperature):
        if not math.isclose(temperature, .6):
            raise ValueError('Each logical reply starts from the Code reference')
        prior = list(self.phase_existing_reply_ids)
        prefix = list(prefix_ids)
        if prior and prefix[-len(prior):] != prior:
            raise ValueError('Physical prompt does not retain the logical reply prefix')
        context = prefix[:-len(prior)] if prior else prefix
        if not prior or self.phase_think_end_id in prior:
            self._reset_support(context, prior)
        elif (self.support_reply_ids != prior or self.support_context_ids != context):
            raise ValueError('Open continuation lacks matching actual support history')
        cap = min(self.returned_budget.allowance(max_new_tokens), self.max_tokens-len(prior))
        self.phase_reply_serial += 1
        role_stops = list(self.stop_token_ids)
        generated, target, proposal = [], [], []
        reply_stopped = False
        try:
            while len(generated) < cap:
                current = prior + generated
                thinking = self.phase_think_end_id not in current
                singleton = singleton_boundary(len(current), self.support_tail)
                if thinking and self.support_trigger is None:
                    if self.early_singleton_enabled and singleton:
                        self.support_trigger = 'singleton_support'
                    elif len(current) >= LENGTH_BOUNDARY:
                        self.support_trigger = 'length_8192'
                    if self.support_trigger is not None:
                        self.support_trigger_at = len(current)
                native = thinking and self.support_trigger is not None
                requested = cap-len(generated)
                if thinking and not native:
                    requested = min(requested, CHUNK_TOKENS-len(current) % CHUNK_TOKENS)
                params = dict(temperature=1. if native else .6, presence_penalty=0.,
                              top_p=1. if native else .95, top_k=-1 if native else 20)
                self.enable_code_recipe = not native
                self.recipe_parameters = {k:params[k] for k in ['temperature', 'presence_penalty']}
                self.stop_token_ids = role_stops+([self.phase_think_end_id] if thinking else [])
                record = dict(reply_serial=self.phase_reply_serial,
                    phase='native_thought' if native else 'code_thought' if thinking else 'action',
                    recipe_generation=len(self.recipe_records)+1, prefix_reply_tokens=len(current),
                    parameters=params, requested_tokens=requested,
                    singleton_at_boundary=singleton, trigger_reason=self.support_trigger,
                    trigger_at_reply_tokens=self.support_trigger_at,
                    early_singleton_enabled=self.early_singleton_enabled)
                ids, base, q, stopped = await CodeRecipeLLM._generate_suffix_at_temperature(
                    self, prefix+generated, requested, usage, params['temperature'])
                generated.extend(ids)
                target.extend(base)
                proposal.extend(q)
                self.support_reply_ids = prior+generated
                if thinking and not native:
                    counts = self.recipe_records[-1]['retained_counts']
                    self.support_tail = (self.support_tail+counts)[-SINGLETON_TOKENS:]
                role_stop = any(token in role_stops for token in ids)
                natural_close = bool(ids and ids[-1] == self.phase_think_end_id)
                record.update(returned_tokens=len(ids), natural_thought_close=natural_close,
                              original_role_stop=role_stop)
                self.phase_records.append(record)
                self.phase_emit(record)
                if role_stop:
                    reply_stopped = stopped
                    break
                if thinking and natural_close:
                    continue
                if thinking and not native and not stopped and len(ids) == requested:
                    continue
                reply_stopped = stopped
                break
        finally:
            self.stop_token_ids = role_stops
        self._last_experience_scores = dict(new_target_logprobs=list(target),
            new_memory_logprobs=list(target), new_original_logprobs=None,
            original_score_requested=False, memory_score_source='actual support/length-conditioned recipe',
            same_context_rescore_eliminated=True)
        return generated, target, proposal, reply_stopped

    async def continue_action_response(self, **kwargs):
        response = await super().continue_action_response(**kwargs)
        response.extra['dual_logprobs']['base_logprob_source'] = 'singleton_length_conditioned_recipe_reference'
        return response


class SingletonLengthThoughtAgent(CodeRecipeAgent):
    LLM_CLASS = SingletonLengthThoughtLLM

    def __init__(self, *args, experiment_arm='singleton_length_thought_native', **kwargs):
        if experiment_arm not in ['singleton_length_thought_native', 'chunk_length_thought_control']:
            raise ValueError(experiment_arm)
        self.singleton_length_arm = experiment_arm
        super().__init__(*args, experiment_arm='code_recipe', **kwargs)
        self._llm.early_singleton_enabled = experiment_arm == 'singleton_length_thought_native'

    async def run(self, instruction, environment, context):
        self._llm.phase_emit = lambda record:self._event('singleton_length_thought_stage', **record)
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata['code_recipe_round157'].update(arm=self.singleton_length_arm,
                temperature=None, top_p=None, top_k=None, presence_penalty=0.,
                parameters_are_final_state=False, parameters_vary_by_prefix=True)
            context.metadata['singleton_length_thought_round264'] = dict(arm=self.singleton_length_arm,
                chunk_tokens=CHUNK_TOKENS, singleton_tokens=SINGLETON_TOKENS,
                length_boundary=LENGTH_BOUNDARY, stages=self._llm.phase_records,
                max_logical_reply_tokens=self._llm.max_tokens, natural_thought_close_only=True,
                forced_tokens=0, discarded_generated_tokens=0, alternate_paths=0, critic_calls=0,
                repeated_prefix_inputs_charged=True, extra_scoring_forwards=0,
                reference='Actual per-stage Code/Native policy; same-forward actual filtered density.',
                task_gain_proven=False, whole_trajectory_RL_distribution_claim=False)

    def version(self):
        return '2026.10.17-round264-'+self.singleton_length_arm
