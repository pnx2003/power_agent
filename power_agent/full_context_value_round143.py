"""Value review retains the entire model conditioning prefix and resource state."""
import json
import math
import time

import httpx

from power_agent.biased_anchor_features_round141 import anchor_features
from power_agent.full_support_prefix_value_round138 import FullSupportPrefixValueLLM,FullSupportPrefixValueAgent
from power_agent.prefix_value_decoding_round127 import success_probability

def review_context(tokenizer,native_prefix,candidate,resources):
    instruction=('The preceding assistant message is an UNFINISHED reasoning/action prefix, not an executed command. '
        'Using the original task and ALL observed results in this conversation, estimate eventual task success if the frozen original agent continues this exact prefix. '
        'Do not assume proposed commands have run or that intended artifacts exist. Account for unresolved errors, unmet requirements, and remaining resources. '
        'Do not solve the task or generate a continuation. A=likely eventual success; B=likely eventual failure. Output A or B only.\n'
        'Resource state: '+json.dumps(resources,sort_keys=True))
    suffix='<|im_end|>\n<|im_start|>user\n'+instruction+'<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n'
    return list(native_prefix)+[candidate]+tokenizer.encode(suffix,add_special_tokens=False).ids

class FullContextValueLLM(FullSupportPrefixValueLLM):
    async def _generate_suffix_at_temperature(self,prefix_ids,max_new_tokens,usage,temperature):
        self.full_native_input_ids=list(prefix_ids)
        return await super()._generate_suffix_at_temperature(prefix_ids,max_new_tokens,usage,temperature)

    async def _values(self,partial,candidates,usage):
        prefix=self.full_native_input_ids+list(partial)
        resources=dict(remaining_wall_seconds=max(0.,self.process_deadline-time.monotonic()) if self.process_deadline else None,
            remaining_physical_decode_tokens=self.returned_budget.limit-self.returned_budget.used,per_reply_cap=self.max_tokens)
        contexts=[review_context(self.tokenizer,prefix,a,resources) for a in candidates]
        if max(map(len,contexts))+1>=self.max_input_tokens:
            self.value_query_mode='identity_context_limit'
            return [.5]*len(candidates),[]
        self.value_query_mode='full_native_context_with_resources'
        timeout=120.
        if self.process_deadline:timeout=min(timeout,max(.1,self.process_deadline-time.monotonic()))
        started=time.monotonic()
        try:features,rows=await anchor_features(self._client,self.api_base,contexts,[32,33],timeout=timeout)
        except httpx.TimeoutException as error:
            if self.process_deadline and time.monotonic()>=self.process_deadline:raise TimeoutError('Original task deadline reached during full-context value query') from error
            raise
        scores=[]
        for row in rows:
            meta=row['meta_info'];usage.add_meta(meta,request_kind='base_score',elapsed_sec=(time.monotonic()-started)/len(rows))
            self.returned_budget.charge(meta['completion_tokens'])
            by={r[1]:r[0] for r in meta['output_top_logprobs'][0]};scores.extend([by[32],by[33]])
        return [success_probability(f[0],f[1]) for f in features],scores

class FullContextValueAgent(FullSupportPrefixValueAgent):
    LLM_CLASS=FullContextValueLLM

    def version(self):return '2026.10.16-round143-full-context-'+self.mass_arm
