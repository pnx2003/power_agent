"""One-path value control preserving all native probability outside top-k."""
import math
import json
import time

from power_agent.full_action_semantic_sampling_round84 import FullActionSemanticLLM,FullActionSemanticTB21Agent
from power_agent.prefix_value_decoding_round127 import PrefixValueLLM,PrefixValueAgent
from power_agent.full_support_value_math_round138 import conditional_update,repair_native_proposal

class FullSupportPrefixValueLLM(PrefixValueLLM):
    def __init__(self,*args,value_update_kind='success_moment',full_support_stride=None,**kwargs):
        if full_support_stride is not None:kwargs['process_stride']=int(full_support_stride)
        super().__init__(*args,**kwargs)
        self.value_update_kind=value_update_kind
        self._capture_native_topk=False

    async def _post_generate(self,payload):
        capture=self._capture_native_topk and payload['sampling_params']['max_new_tokens']>0
        if capture:payload=dict(payload,top_logprobs_num=self.process_top_k)
        result=await super()._post_generate(payload)
        if capture:
            self._last_native_topk=result['meta_info']['output_top_logprobs']
        return result

    async def _generate_suffix_at_temperature(self,prefix_ids,max_new_tokens,usage,temperature):
        if not math.isclose(temperature,1.):raise ValueError('Native T=1 required')
        self.process_generation+=1
        generated=[];proposal=[];base=[];stopped=False
        while len(generated)<max_new_tokens and not stopped:
            if self.process_deadline and time.monotonic()>=self.process_deadline:
                raise TimeoutError('Original task deadline reached during full-support guidance')
            width=min(self.process_stride,max_new_tokens-len(generated))
            self._capture_native_topk=True
            try:
                ids,q,p,stopped=await FullActionSemanticLLM._generate_suffix_at_temperature(self,list(prefix_ids)+generated,width,usage,temperature)
            finally:self._capture_native_topk=False
            if not ids:raise RuntimeError('Native continuation made no progress')
            generated.extend(ids);proposal.extend(q);base.extend(p)
            # Stopping tokens are outside the modifiable set, so their native
            # mass and stopping semantics are preserved even in this branch.
            if stopped:continue
            entries=[r for r in self._last_native_topk[-1] if r[1] not in self.stop_token_ids]
            candidates=[int(r[1]) for r in entries]
            native=ids[-1]
            if native not in candidates:continue
            native_logprob=q[-1]
            if not math.isclose(native_logprob,entries[candidates.index(native)][0],abs_tol=1e-5):
                raise RuntimeError('Native proposal and same-forward top-k probabilities are misaligned')
            values,critic_lp=await self._values(generated[:-1],candidates,usage)
            update=conditional_update([math.exp(r[0]) for r in entries],values,self.process_beta,self.value_update_kind)
            chosen=repair_native_proposal(native,candidates,update,self._rng.random(),self._rng.random())
            index=candidates.index(chosen)
            generated[-1]=chosen
            # q_full(a)=m*q_S(a); outside S retains its native probability.
            proposal[-1]=math.log(update['support_mass']*update['guided_conditional'][index])
            base[-1]=entries[index][0]
            record=dict(generation=self.process_generation,offset=len(generated)-1,native_proposal=native,native_proposal_logprob=native_logprob,selected_token=chosen,
                candidate_token_ids=candidates,process_values=values,critic_label_logprobs=critic_lp,update_kind=self.value_update_kind,
                value_query_mode=getattr(self,'value_query_mode','compact_self_critic'),
                support_preserved=True,native_outside_support_unchanged=True,changed_native_proposal=chosen!=native,
                alternative_tails_generated=0,candidate_commands_executed=0,**update)
            self.process_records.append(record);self.process_emit(record)
        return generated,proposal,base,stopped


class FullSupportPrefixValueAgent(PrefixValueAgent):
    LLM_CLASS=FullSupportPrefixValueLLM

    def __init__(self,*args,experiment_arm='mass_value',**kwargs):
        if experiment_arm not in ('mass_value','mass_zero'):raise ValueError(experiment_arm)
        self.mass_arm=experiment_arm
        super().__init__(*args,experiment_arm='process_zero' if experiment_arm=='mass_zero' else 'process_value',**kwargs)

    async def run(self,instruction,environment,context):
        def emit(record):
            with (self.logs_dir/'full_support_value_steps.jsonl').open('a') as stream:
                stream.write(json.dumps(record,ensure_ascii=False)+'\n')
        self._llm.process_emit=emit
        try:return await FullActionSemanticTB21Agent.run(self,instruction,environment,context)
        finally:
            records=self._llm.process_records
            context.metadata['full_support_value_round138']=dict(arm=self.mass_arm,stride=self._llm.process_stride,beta=self._llm.process_beta,
                update_kind=self._llm.value_update_kind,guidance_steps=len(records),
                changed_native_tokens=sum(r['changed_native_proposal'] for r in records),
                all_physical_output_charged=self.returned_budget.used,full_support_preserved=True,
                alternative_tails_generated=0,alternate_environments=0,
                oracle_Q_error_verified=False,resource_opportunity_cost_bound_verified=False)

    def version(self):return '2026.10.16-round138-full-support-'+self.mass_arm
