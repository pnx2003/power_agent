"""Supervised prefix-value critic with one compiled forward per candidate token."""
import json
from pathlib import Path
import time

import httpx

from power_agent.compiled_prefix_value_round134 import compile_readout
from power_agent.prefix_value_decoding_round127 import PrefixValueAgent,PrefixValueLLM,success_probability


class LearnedPrefixValueLLM(PrefixValueLLM):
    def __init__(self,*args,process_head_path,process_target_task,process_processor_path,learned_stride=64,**kwargs):
        model=json.loads(Path(process_head_path).read_text())
        if process_target_task in model['training_tasks']:
            raise ValueError('Online target task overlaps the value-head training tasks')
        self.learned_head_path=process_head_path;self.learned_target_task=process_target_task
        self.learned_head=compile_readout(model)
        self.learned_processor=json.loads(Path(process_processor_path).read_text())['compiled_value']
        self.critic_generated_tokens=0
        kwargs['process_stride']=int(learned_stride)
        super().__init__(*args,**kwargs)

    async def _values(self,partial,candidates,usage):
        inputs,_=self._critic_inputs(partial,candidates)
        contexts=[ids[:-1] for ids in inputs[::2]]
        payload=dict(input_ids=contexts,custom_logit_processor=self.learned_processor,
            sampling_params=dict(max_new_tokens=1,temperature=1.,top_p=1.,top_k=-1,sampling_seed=2026101601,custom_params=dict(value_head=self.learned_head)),
            return_logprob=True,logprob_start_len=-1,top_logprobs_num=2)
        started=time.monotonic();timeout=120.
        if self.process_deadline:timeout=min(timeout,max(.1,self.process_deadline-started))
        try:
            response=await self._client.post(self.api_base.rstrip('/').removesuffix('/v1')+'/generate',json=payload,timeout=timeout)
        except httpx.TimeoutException as error:
            if self.process_deadline and time.monotonic()>=self.process_deadline:
                raise TimeoutError('Original task deadline reached during learned-value query') from error
            raise
        response.raise_for_status();rows=response.json()
        if not isinstance(rows,list):rows=[rows]
        assert len(rows)==len(candidates)
        scores=[]
        for row in rows:
            meta=row['meta_info'];usage.add_meta(meta,request_kind='base_score',elapsed_sec=(time.monotonic()-started)/len(rows))
            self.returned_budget.charge(meta['completion_tokens']);self.critic_generated_tokens+=meta['completion_tokens']
            assert meta['completion_tokens']==1
            labels={p[1]:p[0] for p in meta['output_top_logprobs'][0]}
            assert set(labels)=={32,33};scores.extend([labels[32],labels[33]])
        return [success_probability(scores[i],scores[i+1]) for i in range(0,len(scores),2)],scores


class LearnedPrefixValueAgent(PrefixValueAgent):
    LLM_CLASS=LearnedPrefixValueLLM

    def __init__(self,*args,experiment_arm='learned_value',**kwargs):
        if experiment_arm not in ('learned_value','learned_zero','learned_value256'):raise ValueError(experiment_arm)
        self.learned_arm=experiment_arm
        super().__init__(*args,experiment_arm='process_zero' if experiment_arm=='learned_zero' else 'process_value',**kwargs)

    async def run(self,instruction,environment,context):
        try:return await super().run(instruction,environment,context)
        finally:
            metadata=context.metadata['prefix_value_round127']
            metadata.update(arm=self.learned_arm,value_estimator='Frozen Qwen critic features plus whole-task-held-out supervised logistic value head; compiled into two output logits.',
                stride=self._llm.process_stride,
                head=self._llm.learned_head_path,target_task=self._llm.learned_target_task,critic_generated_tokens=self._llm.critic_generated_tokens,
                candidate_agent_tails_generated=0,student_weights_updated=False)

    def version(self):return '2026.10.16-round135-supervised-single-path-prefix-value-'+self.learned_arm
