"""Bounded native thought and state-matched recovery-potential action MH."""
from dataclasses import dataclass,replace
import math
import time

from harbor.models.metric import UsageInfo
from power_agent.action_prefill_reference_agent import ACTION_INPUT_PREFILL
from power_agent.direct_action_reference_agent import CLOSED_HEADER,OPEN_HEADER
from power_agent.public_repair_memory_round71 import PublicRepairMemory,error_entities
from power_agent.tb21_completion_aware_round68 import CompletionAwareLLM,CompletionAwareTB21Agent
from power_agent.tb21_local_sampling_round61 import LocalPrefixLLM
from research.sampling.power_sampling import render_qwen_chat,_Usage


@dataclass
class NativePromptEncoding:
    ids:list[int]


class ThoughtActionTokenizer:
    def __init__(self,original,owner):self.original,self.owner=original,owner

    def encode(self,text,*args,**kwargs):
        if not text.endswith(OPEN_HEADER):return self.original.encode(text,*args,**kwargs)
        if self.owner.completion_confirmation_mode:
            return self.original.encode(text[:-len(OPEN_HEADER)]+CLOSED_HEADER,*args,**kwargs)
        if not self.owner.current_thought_ids:
            return self.original.encode(text[:-len(OPEN_HEADER)]+CLOSED_HEADER+ACTION_INPUT_PREFILL,*args,**kwargs)
        head=self.original.encode(text,*args,**kwargs).ids
        return NativePromptEncoding(head+list(self.owner.current_thought_ids)+self.owner.thought_closing_input_ids+self.original.encode(ACTION_INPUT_PREFILL,add_special_tokens=False).ids)

    def __getattr__(self,name):return getattr(self.original,name)


def repair_log_accept(old_p0,new_p0,old_qe,new_qe,old_B,new_B,weight=2.):
    return min(0.,math.fsum(new_p0)-math.fsum(old_p0)+weight*(new_B-old_B)
               -math.fsum(new_qe)+math.fsum(old_qe))


class BoundedRepairLLM(CompletionAwareLLM):
    REPAIR_MEMORY_CLASS=PublicRepairMemory
    REPAIR_PREFIX_TOKENS=128
    ERROR_ENTITIES=staticmethod(error_entities)
    REQUIRES_ERROR_ENTITIES=True
    def __init__(self,*args,bounded_thought_tokens=256,repair_mode='noguide',**kwargs):
        super().__init__(*args,**kwargs)
        self.bounded_thought_tokens=int(bounded_thought_tokens)
        self.repair_mode=repair_mode;self.repair_cases=[];self.repair_feedback='';self.repairs_used=0
        self.current_thought_ids=[];self.thought_closing_input_ids=[];self.thought_records=[]
        original=self.tokenizer
        while hasattr(original,'original'):original=original.original
        self.base_tokenizer=original
        self.tokenizer=ThoughtActionTokenizer(original,self)

    async def _bounded_thought(self,kwargs):
        self.current_thought_ids=[];self.thought_closing_input_ids=[]
        usage=_Usage()
        maximum=min(self.bounded_thought_tokens,self.returned_budget.limit-self.returned_budget.used-2048)
        if maximum<=0:return usage
        messages=list(kwargs['message_history'])+[dict(role='user',content=kwargs['prompt'])]
        prompt=self.base_tokenizer.encode(render_qwen_chat(messages),add_special_tokens=False).ids
        prompt,_=self._fit_prompt_ids(prompt,context_limit=self.max_input_tokens,max_new_tokens=self.max_tokens+self.bounded_thought_tokens+64)
        close_ids=self.base_tokenizer.encode('</think>',add_special_tokens=False).ids
        if len(close_ids)!=1:raise RuntimeError('Native thought close tag is not one token')
        started=time.monotonic()
        data=await self._post_generate(dict(input_ids=prompt,
            sampling_params=dict(max_new_tokens=maximum,temperature=1.,top_p=1.,top_k=-1,
                stop_token_ids=list(set(self.stop_token_ids+close_ids)),skip_special_tokens=False,
                no_stop_trim=True,sampling_seed=kwargs['seed']),
            return_logprob=True,return_text_in_logprobs=False,logprob_start_len=len(prompt)-1))
        meta=data['meta_info'];usage.add_meta(meta,request_kind='proposal_generation',elapsed_sec=time.monotonic()-started)
        self.returned_budget.charge(meta['completion_tokens'])
        ids=list(data['output_ids'])
        if len(ids)!=meta['completion_tokens']:raise RuntimeError('Thought native IDs and physical token count disagree')
        natural_close=bool(ids)and ids[-1]==close_ids[0]
        closing='\n\n'if natural_close else'</think>\n\n'
        self.current_thought_ids=ids
        self.thought_closing_input_ids=self.base_tokenizer.encode(closing,add_special_tokens=False).ids
        self.thought_records.append(dict(native_ids=ids,emitted_tokens=len(ids),maximum=maximum,
            natural_close=natural_close,closing_input_ids=self.thought_closing_input_ids,
            closing_is_model_input_not_emitted_output=True,thought_fixed_before_action_MH=True,
            thought_generated_under_q0=True))
        return usage

    async def _candidate_potential(self,cases,tokens,usage):
        return self.REPAIR_MEMORY_CLASS.compatibility(cases,self.tokenizer.decode(tokens),self.repair_feedback)

    async def _action_response(self,kwargs):
        native=super(LocalPrefixLLM,self).continue_action_response
        cases=list(self.repair_cases)
        fresh=not kwargs['prefix_token_ids']
        guide=self.REPAIR_MEMORY_CLASS.guide(cases)
        remaining=self.returned_budget.limit-self.returned_budget.used
        width=self.REPAIR_PREFIX_TOKENS
        entities=self.ERROR_ENTITIES(self.repair_feedback)
        enabled=(fresh and self.repair_mode in('mh','q0mh')and bool(cases)
                 and(bool(entities)or not self.REQUIRES_ERROR_ENTITIES)and self.repairs_used<2
                 and kwargs['max_new_tokens']>=width and remaining>=2*width+2048)
        if not enabled:
            if self.repair_mode=='lesson'and guide:
                kwargs=dict(kwargs,prompt=kwargs['prompt']+guide)
            return await native(**kwargs)
        self.repairs_used+=1
        short=dict(kwargs,max_new_tokens=width)
        primary=await native(**short)
        p0_prefix=list(primary.prompt_token_ids)
        q0_proposal=self.repair_mode=='q0mh'
        proposal=await native(**dict(short,prompt=kwargs['prompt'] if q0_proposal else kwargs['prompt']+guide,
            seed=(kwargs['seed']+104729)%(2**31-1)))
        qe_prefix=list(proposal.prompt_token_ids)
        old_p0=primary.extra['dual_logprobs']['proposal_logprobs']
        new_qe=proposal.extra['dual_logprobs']['proposal_logprobs']
        scores=_Usage()
        if q0_proposal:
            old_qe=list(old_p0);new_p0=list(new_qe)
        else:
            old_qe=await self._score_original_prefix(qe_prefix,primary.completion_token_ids,scores)
            new_p0=await self._score_original_prefix(p0_prefix,proposal.completion_token_ids,scores)
        old_B=await self._candidate_potential(cases,primary.completion_token_ids,scores)
        new_B=await self._candidate_potential(cases,proposal.completion_token_ids,scores)
        logA=min(0.,2*(new_B-old_B)) if q0_proposal else repair_log_accept(old_p0,new_p0,old_qe,new_qe,old_B,new_B)
        logU=math.log(max(self.local_rng.random(),1e-300));accepted=logU<logA
        chosen=proposal if accepted else primary
        chosen_p0=new_p0 if accepted else old_p0
        record=dict(generation=len(self.thought_records),width=width,accepted=accepted,
            log_accept=logA,log_uniform=logU,primary_ids=primary.completion_token_ids,
            proposal_ids=proposal.completion_token_ids,primary_log_p0=math.fsum(old_p0),
            proposal_log_p0=math.fsum(new_p0),primary_log_qe=math.fsum(old_qe),
            proposal_log_qe=math.fsum(new_qe),primary_B=old_B,proposal_B=new_B,
            potential_weight=2.,target='q0(native stopping-prefix | fixed state, fixed native thought) * exp(2B)',
            public_error_entities=entities,
            initial_draw='q0',independent_proposal='q0' if q0_proposal else 'qe, temporary matched-success recovery guide',
            tail_policy='q0 conditional on selected native IDs',candidate_tools_executed=0,
            cases=[dict(task_name=c['task_name'],features=c['features'],error_classes=c['error_classes'])for c in cases],
            score_requests=scores.base_score_requests,score_input_tokens=scores.prompt_tokens,
            score_seconds=scores.base_score_time_sec,potential_not_success_probability=True,
            finite_update_not_exact_sample=True)
        self.local_records.append(record)
        responses=[primary,proposal]
        if chosen.extra['finish_reason']!='stop':
            tail=dict(kwargs,prefix_token_ids=list(chosen.completion_token_ids),
                prefix_proposal_logprobs=list(chosen.extra['dual_logprobs']['proposal_logprobs']),
                prefix_base_logprobs=list(chosen_p0),prefix_target_logprobs=list(chosen_p0),
                max_new_tokens=kwargs['max_new_tokens']-len(chosen.completion_token_ids))
            if tail['max_new_tokens']>0:
                chosen=await native(**tail);responses.append(chosen)
        usage=UsageInfo(prompt_tokens=scores.prompt_tokens+sum(r.usage.prompt_tokens for r in responses),
            completion_tokens=scores.completion_tokens+sum(r.usage.completion_tokens for r in responses),
            cache_tokens=scores.cache_tokens+sum(r.usage.cache_tokens or 0 for r in responses),cost_usd=0.)
        return replace(chosen,usage=usage,extra=dict(chosen.extra,local_prefix_mh=record))

    async def continue_action_response(self,**kwargs):
        confirmation=self.completion_confirmation_mode
        thought_usage=_Usage()
        if confirmation:
            self.current_thought_ids=[];self.thought_closing_input_ids=[]
            response=await super(LocalPrefixLLM,self).continue_action_response(**kwargs)
        else:
            if not kwargs['prefix_token_ids']:thought_usage=await self._bounded_thought(kwargs)
            response=await self._action_response(kwargs)
        usage=UsageInfo(prompt_tokens=response.usage.prompt_tokens+thought_usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens+thought_usage.completion_tokens,
            cache_tokens=(response.usage.cache_tokens or 0)+thought_usage.cache_tokens,
            cost_usd=response.usage.cost_usd)
        response.extra['action_prefill'].update(enabled=not confirmation,
            input_literal=ACTION_INPUT_PREFILL if not confirmation else'',
            completion_confirmation_mode=confirmation,mode_fixed_inside_current_response=True)
        response.extra['bounded_thought']=dict(emitted_ids=list(self.current_thought_ids),
            thought_is_separate_native_generation=True,closing_input_not_output=True,
            action_likelihood_conditional_on_frozen_thought=True)
        return replace(response,usage=usage)


class BoundedRepairTB21Agent(CompletionAwareTB21Agent):
    LLM_CLASS=BoundedRepairLLM
    REPAIR_MEMORY_CLASS=PublicRepairMemory

    def __init__(self,*args,experiment_arm='bounded_noguide',repair_index_path,**kwargs):
        modes={'bounded_noguide':'noguide','bounded_lesson':'lesson','bounded_repair_mh':'mh','bounded_repair_q0mh':'q0mh'}
        kwargs['llm_kwargs']=dict(kwargs.get('llm_kwargs')or{},bounded_thought_tokens=256,repair_mode=modes[experiment_arm])
        super().__init__(*args,experiment_arm='prefill',**kwargs)
        self.experiment_arm=experiment_arm;self.diagnostic_arm='base'
        self._repair_memory=self.REPAIR_MEMORY_CLASS(repair_index_path)
        self._repair_instruction='';self._repair_state_records=[]
        self._llm.tokenizer=ThoughtActionTokenizer(self._llm.base_tokenizer,self._llm)

    async def _run_agent_loop(self,initial_prompt,chat,original_instruction=''):
        self._repair_instruction=original_instruction or initial_prompt
        return await super()._run_agent_loop(initial_prompt,chat,original_instruction)

    def _context_for_state(self,root_chat,root_prompt,turns):
        result=super()._context_for_state(root_chat,root_prompt,turns)
        feedback=turns[-1].terminal_output if turns else''
        cases=[]if result[2]else self._repair_memory.retrieve(self._repair_instruction,feedback)
        self._llm.repair_cases=cases
        self._llm.repair_feedback=feedback
        self._repair_state_records.append(dict(retained_turns=len(turns),confirmation=bool(result[2]),
            case_names=[c['task_name']for c in cases],public_feedback_only=True))
        return result

    async def run(self,instruction,environment,context):
        try:return await super().run(instruction,environment,context)
        finally:
            context.metadata['bounded_repair_round72']=dict(arm=self.experiment_arm,
                thought_records=self._llm.thought_records,state_records=self._repair_state_records,
                max_thought_tokens=256,all_physical_generation=self.returned_budget.used,
                no_current_task_grade_in_memory=True,Fable_calls=0)

    def version(self):return '2026.10.13-round72-bounded-thought-public-repair-prefix-MH'
