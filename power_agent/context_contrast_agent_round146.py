"""Full-support generation control using full/short-context density contrast."""
import math
import time

import httpx

from power_agent.biased_anchor_features_round141 import anchor_features
from power_agent.context_contrast_round145 import contrast_scores
from power_agent.full_support_prefix_value_round138 import FullSupportPrefixValueLLM,FullSupportPrefixValueAgent

class ContextContrastLLM(FullSupportPrefixValueLLM):
    def __init__(self,*args,**kwargs):
        kwargs['value_update_kind']='exponential'
        super().__init__(*args,**kwargs)
        self.short_context_score_tokens=0

    async def _generate_suffix_at_temperature(self,prefix_ids,max_new_tokens,usage,temperature):
        self.current_native_input_ids=list(prefix_ids)
        return await super()._generate_suffix_at_temperature(prefix_ids,max_new_tokens,usage,temperature)

    async def _values(self,partial,candidates,usage):
        short=(self.current_native_input_ids+list(partial))[-64:]
        entries={r[1]:r[0] for r in self._last_native_topk[-1]}
        probabilities=[math.exp(entries[a]) for a in candidates];mass=sum(probabilities)
        conditional=[p/mass for p in probabilities]
        timeout=120.
        if self.process_deadline:timeout=min(timeout,max(.1,self.process_deadline-time.monotonic()))
        started=time.monotonic()
        try:features,rows=await anchor_features(self._client,self.api_base,[short],candidates,timeout=timeout)
        except httpx.TimeoutException as error:
            if self.process_deadline and time.monotonic()>=self.process_deadline:raise TimeoutError('Original task deadline reached during short-context scoring') from error
            raise
        meta=rows[0]['meta_info'];usage.add_meta(meta,request_kind='base_score',elapsed_sec=time.monotonic()-started)
        self.returned_budget.charge(meta['completion_tokens']);self.short_context_score_tokens+=meta['completion_tokens']
        scores=contrast_scores(conditional,features[0],clip=2.)
        # Parent uses beta4. This normalization produces exp(score), not an
        # estimated success probability: exp(4*(score+2)/4) proportional exp(score).
        values=[(s+2.)/4. for s in scores]
        self.value_query_mode='bounded_full_over_short_context_log_density_ratio'
        weak_logprobs={r[1]:r[0] for r in rows[0]['meta_info']['output_top_logprobs'][0]}
        return values,[weak_logprobs[a] for a in candidates]

class ContextContrastAgent(FullSupportPrefixValueAgent):
    LLM_CLASS=ContextContrastLLM

    def __init__(self,*args,experiment_arm='contrast_value',**kwargs):
        if experiment_arm not in ('contrast_value','contrast_zero'):raise ValueError(experiment_arm)
        self.contrast_arm=experiment_arm
        super().__init__(*args,experiment_arm='mass_zero' if experiment_arm=='contrast_zero' else 'mass_value',**kwargs)

    async def run(self,instruction,environment,context):
        try:return await super().run(instruction,environment,context)
        finally:
            context.metadata['full_support_value_round138'].update(arm=self.contrast_arm,
                score='Centered log density ratio of full native context versus exact last64 token context, clipped[-2,2].',
                values_are_success_probabilities=False,score_generated_tokens=self._llm.short_context_score_tokens,
                original_reply_cap=80000,critic_labels_or_official_tests_used_online=False)

    def version(self):return '2026.10.16-round146-full-support-context-contrast-'+self.contrast_arm
