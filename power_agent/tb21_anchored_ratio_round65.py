"""One local independence-MH update using a disclosed experience ratio."""
from dataclasses import replace
import math
import time

from harbor.models.metric import UsageInfo
from power_agent.tb21_local_sampling_round61 import LocalPrefixLLM
from power_agent.tb21_resource_aware_agent_round64 import ResourceAwareTB21Agent
from research.sampling.power_sampling import _Usage


def ratio_log_accept(old_exp, new_exp, old_original, new_original, beta):
    delta = (math.fsum(new_exp) - math.fsum(new_original)
             - math.fsum(old_exp) + math.fsum(old_original))
    return min(0., (beta - 1.) * delta)


class AnchoredExperienceLLM(LocalPrefixLLM):
    def __init__(self, *args, ratio_mh=False, ratio_beta=1.3, **kwargs):
        super().__init__(*args, **kwargs)
        self.ratio_mh = bool(ratio_mh)
        self.ratio_beta = float(ratio_beta)

    async def _score_original_prefix(self, prefix, tokens, usage):
        started = time.monotonic()
        data = await self._post_generate(dict(input_ids=prefix + tokens,
            sampling_params=dict(max_new_tokens=0, temperature=1.),
            return_logprob=True, return_text_in_logprobs=False,
            logprob_start_len=len(prefix)-1))
        meta = data['meta_info']
        usage.add_meta(meta, request_kind='base_score',
                       elapsed_sec=time.monotonic()-started)
        if meta['completion_tokens']:
            self.returned_budget.charge(meta['completion_tokens'])
            raise RuntimeError('Native zero-output scoring emitted tokens')
        rows = meta['input_token_logprobs'][1:]
        if [int(row[1]) for row in rows] != tokens:
            raise RuntimeError('Original-context scores have different native token IDs')
        return [float(row[0]) for row in rows]

    async def continue_action_response(self, **kwargs):
        if not self.ratio_mh:
            return await super().continue_action_response(**kwargs)
        if not kwargs['prefix_token_ids']:
            self.local_generations += 1
        width = self.local_prefix_tokens
        remaining = self.returned_budget.limit - self.returned_budget.used
        enabled = (width > 0 and not kwargs['prefix_token_ids']
                   and self.local_generations in (3, 8)
                   and kwargs['max_new_tokens'] >= width
                   and remaining >= 2 * width + 2048)
        # Bypass the parent's pure-power MH while retaining its native policy.
        native = super(LocalPrefixLLM, self).continue_action_response
        if not enabled:
            return await native(**kwargs)
        short = dict(kwargs, max_new_tokens=width)
        primary = await native(**short)
        original_prefix = list(self._unconditioned_prefix_ids)
        proposed = await native(**dict(short, seed=(kwargs['seed']+104729) % (2**31-1)))
        old_exp = primary.extra['dual_logprobs']['proposal_logprobs']
        new_exp = proposed.extra['dual_logprobs']['proposal_logprobs']
        score_usage = _Usage()
        if self.experience_guide:
            old_original = await self._score_original_prefix(
                original_prefix, primary.completion_token_ids, score_usage)
            new_original = await self._score_original_prefix(
                original_prefix, proposed.completion_token_ids, score_usage)
        else:
            old_original, new_original = list(old_exp), list(new_exp)
        log_accept = ratio_log_accept(old_exp, new_exp, old_original,
                                      new_original, self.ratio_beta)
        log_uniform = math.log(max(self.local_rng.random(), 1e-300))
        accepted = log_uniform < log_accept
        selected = proposed if accepted else primary
        record = dict(generation=self.local_generations, width=width,
            beta=self.ratio_beta, accepted=accepted, log_accept=log_accept,
            log_uniform=log_uniform, primary_ids=primary.completion_token_ids,
            proposal_ids=proposed.completion_token_ids,
            primary_log_q=math.fsum(old_exp), proposal_log_q=math.fsum(new_exp),
            primary_log_q0=math.fsum(old_original), proposal_log_q0=math.fsum(new_original),
            original_prefix_tokens=len(original_prefix),
            score_requests=score_usage.base_score_requests,
            score_input_tokens=score_usage.prompt_tokens,
            score_seconds=score_usage.base_score_time_sec,
            target='q0(stopping-prefix)^(1-beta) * q_exp(stopping-prefix)^beta',
            proposal='independent q_exp at T1',
            heuristic_not_success_probability=True,
            finite_update_not_exact_sample=True, candidate_tools_executed=0)
        self.local_records.append(record)
        responses = [primary, proposed]
        if selected.extra['finish_reason'] != 'stop':
            dual = selected.extra['dual_logprobs']
            tail = dict(kwargs, prefix_token_ids=list(selected.completion_token_ids),
                prefix_proposal_logprobs=list(dual['proposal_logprobs']),
                prefix_base_logprobs=list(dual['base_logprobs']),
                prefix_target_logprobs=list(selected.extra['target_logprobs']),
                max_new_tokens=kwargs['max_new_tokens']-len(selected.completion_token_ids))
            if tail['max_new_tokens'] > 0:
                selected = await native(**tail)
                responses.append(selected)
        usage = UsageInfo(
            prompt_tokens=score_usage.prompt_tokens+sum(r.usage.prompt_tokens for r in responses),
            completion_tokens=score_usage.completion_tokens+sum(r.usage.completion_tokens for r in responses),
            cache_tokens=score_usage.cache_tokens+sum(r.usage.cache_tokens or 0 for r in responses),
            cost_usd=0.)
        return replace(selected, usage=usage,
            extra=dict(selected.extra, local_prefix_mh=record))


class AnchoredRatioTB21Agent(ResourceAwareTB21Agent):
    LLM_CLASS = AnchoredExperienceLLM

    def __init__(self, *args, experiment_arm='base', **kwargs):
        ratio = experiment_arm == 'ratio128'
        kwargs['llm_kwargs'] = dict(kwargs.get('llm_kwargs') or {},
                                    ratio_mh=ratio, ratio_beta=1.3)
        super().__init__(*args,
            experiment_arm='prefill_mh128' if ratio else experiment_arm, **kwargs)
        self.experiment_arm = experiment_arm

    def version(self):
        return '2026.10.13-round65-original-resources-experience-ratio'
