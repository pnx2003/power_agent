"""Native Qwen coding recipe, with actual joint top-k/top-p densities.

The running SGLang FlashInfer sampler returns temperature-scaled logprobs
before filtering. Its joint filter accepts whole probability-tie groups when
the strictly greater group has count<k and mass<p. Reconstruct the retained
mass from same-forward top64 values, including boundary ties. This reference
is the recipe itself, not unrestricted T1. Float32 logprob transport makes
the reconstructed densities numerical approximations.
"""
import json
import math
import time

from power_agent.full_action_semantic_sampling_round84 import FullActionSemanticLLM, FullActionSemanticTB21Agent


def retained_mass(top_logprobs, top_p=.95, top_k=20):
    prefix_mass = 0.
    prefix_count = 0
    weights = []
    offset = 0
    while offset < len(top_logprobs):
        end = offset + 1
        while end < len(top_logprobs) and top_logprobs[end][0] == top_logprobs[offset][0]:
            end += 1
        if prefix_count >= top_k or prefix_mass >= top_p:
            break
        if end == len(top_logprobs):
            raise ValueError('Top-logprob telemetry did not bracket the retained boundary tie group')
        group = [math.exp(entry[0]) for entry in top_logprobs[offset:end]]
        weights.extend(group)
        prefix_mass = math.fsum(weights)
        prefix_count += len(group)
        offset = end
    return math.fsum(weights), len(weights)


class CodeRecipeLLM(FullActionSemanticLLM):
    def __init__(self, *args, **kwargs):
        kwargs.update(direct_action_mode=False, action_prefill_mode=False, full_action_mh=False,
                      sglang_dual_logprobs=False)
        super().__init__(*args, **kwargs)
        self.enable_code_recipe = False
        self.recipe_records = []
        self.recipe_emit = lambda record: None

    async def _generate_suffix_at_temperature(self, prefix_ids, max_new_tokens, usage, temperature):
        recipe = getattr(self, 'recipe_parameters', None) or dict(
            temperature=.6 if self.enable_code_recipe else 1., presence_penalty=0.)
        expected = recipe['temperature']
        if not math.isclose(temperature, expected):
            raise ValueError(('Recipe temperature must match actual requested temperature', temperature, expected))
        max_new_tokens = self.returned_budget.allowance(max_new_tokens)
        params = dict(max_new_tokens=max_new_tokens, temperature=temperature,
                      top_p=recipe.get('top_p',.95) if self.enable_code_recipe else 1.,
                      top_k=recipe.get('top_k',20) if self.enable_code_recipe else -1,
                      min_p=0., presence_penalty=recipe['presence_penalty'], repetition_penalty=1.,
                      stop_token_ids=self.stop_token_ids, skip_special_tokens=False, no_stop_trim=True,
                      sampling_seed=None)
        payload = dict(input_ids=list(prefix_ids), require_reasoning=True, sampling_params=params,
                       return_logprob=True, return_text_in_logprobs=False, logprob_start_len=max(len(prefix_ids)-1, 0),
                       top_logprobs_num=64)
        started = time.monotonic()
        result = await self._post_generate(payload)
        meta = result['meta_info']
        usage.add_meta(meta, request_kind='proposal_generation', elapsed_sec=time.monotonic()-started)
        raw = meta['output_token_logprobs']
        ids = [int(row[1]) for row in raw]
        top = meta['output_top_logprobs']
        if len(top) != len(ids):
            raise ValueError('Every actual sampled token needs same-forward top64 probabilities')
        log_normalizers = []
        counts = []
        corrected = []
        for lp, entries in zip(raw, top, strict=True):
            if self.enable_code_recipe:
                mass, count = retained_mass(entries,top_p=params['top_p'],top_k=params['top_k'])
                if int(lp[1]) not in {int(entry[1]) for entry in entries[:count]}:
                    raise ValueError('Sampled token is outside reconstructed joint-filter support')
                log_mass = math.log(mass)
            else:
                log_mass, count = 0., None
            corrected.append(float(lp[0])-log_mass)
            log_normalizers.append(log_mass)
            counts.append(count)
        record = dict(generation=len(self.recipe_records)+1, code_recipe=self.enable_code_recipe,
                      temperature=temperature, top_p=params['top_p'], top_k=params['top_k'],
                      presence_penalty=params['presence_penalty'],
                      output_tokens=len(ids), log_normalizers=log_normalizers, retained_counts=counts,
                      reference='Actual post-filter recipe reference' if self.enable_code_recipe else 'Unrestricted nativeT1 with identical top64 telemetry',
                      extra_student_continuations=0, extra_scoring_forwards=0)
        self.recipe_records.append(record)
        self.recipe_emit(record)
        self.returned_budget.charge(len(ids))
        self._last_experience_scores = dict(new_target_logprobs=list(corrected),
            new_memory_logprobs=list(corrected), new_original_logprobs=None,
            original_score_requested=False, memory_score_source=record['reference'],
            same_context_rescore_eliminated=True)
        stopped = meta['finish_reason']['type'] == 'stop' or any(token in self.stop_token_ids for token in ids)
        return ids, corrected, list(corrected), stopped

    async def continue_action_response(self, **kwargs):
        response = await super().continue_action_response(**kwargs)
        response.extra['dual_logprobs']['base_logprob_source'] = 'post_filter_recipe_reference' if self.enable_code_recipe else 'native_T1_reference'
        return response


class CodeRecipeAgent(FullActionSemanticTB21Agent):
    LLM_CLASS = CodeRecipeLLM

    def __init__(self, *args, experiment_arm='code_recipe', **kwargs):
        if experiment_arm not in ('code_recipe', 'native_stats'):
            raise ValueError(experiment_arm)
        self.code_recipe_arm = experiment_arm
        super().__init__(*args, experiment_arm='base80k', **kwargs)
        enabled = experiment_arm == 'code_recipe'
        self._llm.enable_code_recipe = enabled
        self._proposal_temperature = self._incumbent_temperature = .6 if enabled else 1.
        self._llm.proposal_temperature = self._proposal_temperature

    async def run(self, instruction, environment, context):
        def emit(record):
            with (self.logs_dir / 'code_recipe_steps_round157.jsonl').open('a') as stream:
                stream.write(json.dumps(record)+'\n')
        self._llm.recipe_emit = emit
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata['code_recipe_round157'] = dict(
                arm=self.code_recipe_arm, natural_thinking=True, max_reply_tokens=self._llm.max_tokens,
                temperature=self._incumbent_temperature, top_p=.95 if self._llm.enable_code_recipe else 1.,
                top_k=20 if self._llm.enable_code_recipe else -1,
                presence_penalty=(getattr(self._llm, 'recipe_parameters', None) or {}).get('presence_penalty', 0.), repetition_penalty=1.,
                parameters_are_final_state=True, per_call_parameters='code_recipe_steps_round157.jsonl and physical-rpc.jsonl',
                one_student_path=True, critic_forwards=0, actual_density='same-forward logprob minus joint-filter log-normalizer',
                sampling_seed=None, server_deterministic_inference=False,
                unrestricted_T1_reference_claim=False, RL_distribution_or_task_gain_claim=False)

    def version(self):
        return '2026.10.16-round157-native-coding-recipe-'+self.code_recipe_arm
