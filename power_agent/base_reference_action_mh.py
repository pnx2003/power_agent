"""Experience mixture proposes actions; original policy remains the reference.

The conditional ideal target is p0(x) exp(lambda*v(x)); q is an explicit
mixture of p0 and a frozen experience policy. All four response likelihoods
are accounted for, including the mixture density rather than its component.
"""
import json
import math
import time

from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo
from research.sampling.power_sampling import _Usage, render_qwen_chat
from power_agent.action_boundary_value_mh import ActionBoundaryValueMH, action_value_prompt


def mixture_log_probability(original, memory, weight):
    if weight==0:return original
    if weight==1:return memory
    a=math.log1p(-weight)+original;b=math.log(weight)+memory
    largest=max(a,b)
    return largest+math.log(math.exp(a-largest)+math.exp(b-largest))


def binary_success_log_potential(success_probability,reward_lambda):
    # For binary terminal R, E[exp(lambda*R)|prefix] is exactly
    # 1+(exp(lambda)-1)*Pr(R=1|prefix), not exp(lambda*E[R]).
    return math.log1p(math.expm1(reward_lambda)*success_probability)


def reference_acceptance_ratio(p0_current,p0_proposed,qm_current,qm_proposed,
                               value_current,value_proposed,reward_lambda,weight):
    qc=mixture_log_probability(p0_current,qm_current,weight)
    qp=mixture_log_probability(p0_proposed,qm_proposed,weight)
    return reward_lambda*(value_proposed-value_current)+p0_proposed-p0_current+qc-qp


class BaseReferenceActionMH(ActionBoundaryValueMH):
    def __init__(self,*args,experience_proposal_weight=.5,
                 reference_value_tilt='binary_success_mgf',
                 reference_anchor_reasoning=True,**kwargs):
        self._experience_proposal_weight=float(experience_proposal_weight)
        if not 0<=self._experience_proposal_weight<=1:
            raise ValueError('experience proposal weight must be in [0,1]')
        if reference_value_tilt not in ('binary_success_mgf','exponential_mean'):
            raise ValueError('unknown reference value tilt')
        self._reference_value_tilt=reference_value_tilt
        self._reference_anchor_reasoning=bool(reference_anchor_reasoning)
        kwargs['experience_use_guide']=False
        super().__init__(*args,**kwargs)
        self._proposal_guide='';self._action_density={}
        self._density_requests=0;self._density_wall_sec=0.
        # Candidate's original-context rescore, current memory-context
        # rescore, and the two critic prefixes can each return one token.
        self._action_overhead_tokens=4

    def version(self):return '2026.10.11-research-base-reference-action-mh1'

    def _sampling_target(self):
        return 'protected fixed-prefix original-policy reference with '+self._reference_value_tilt+' public future-success tilt; explicit mixture proposal correction'

    async def _run_agent_loop(self,initial_prompt,chat,original_instruction=''):
        self._proposal_guide,_=self._experience_context.select(original_instruction or initial_prompt)
        self._event('experience_proposal_reference_frozen',
            proposal_guide_chars=len(self._proposal_guide),reference='original_policy',
            mixture_weight=self._experience_proposal_weight,
            guide_changes_primary_context=False,hidden_reward_used_online=False)
        return await super()._run_agent_loop(initial_prompt,chat,original_instruction)

    def _value_prompt(self,state):
        return action_value_prompt(self._task_instruction,self._proposal_guide,
            state.turns,state.commands,state.complete,self._action_frozen_resources,
            future_policy=dict(model=self._llm.model_name,temperature=1.,
                experience_in_actor_prompt=False,MH=False,
                workflow='Same terminal protocol and remaining task resources; unmodified original policy.'))

    def _reasoning_anchor(self,response):
        if response is None or not self._reference_anchor_reasoning:return 0
        close=self._llm.tokenizer.encode('</think>',add_special_tokens=False).ids
        assert len(close)==1
        try:return response.completion_token_ids.index(close[0])+1
        except ValueError:return 0

    def _candidate_output_tokens(self,response):
        return len(response.completion_token_ids)-(response.extra.get('context_budget') or {}).get('continuation_prefix_tokens',0)

    async def _generate_action_candidate(self,chat,prompt,seed,current=None):
        use_memory=self._rng.random()<self._experience_proposal_weight and bool(self._proposal_guide)
        model=chat._model
        anchor=self._reasoning_anchor(current)
        prefix=current.completion_token_ids[:anchor] if anchor else []
        original_prefix_scores=current.extra['target_logprobs'][:anchor] if anchor else []
        if use_memory:
            model.configure_experience(self._proposal_guide,1.,1.)
        try:
            response=await model.continue_action_response(
                prompt=prompt+self._proposal_guide if use_memory else prompt,
                message_history=chat.messages,prefix_token_ids=prefix,
                prefix_base_logprobs=original_prefix_scores,prefix_proposal_logprobs=original_prefix_scores,
                prefix_target_logprobs=original_prefix_scores,max_new_tokens=self._action_domain_limit-anchor,
                sampling_temperature=1.,seed=seed)
        finally:
            model.configure_experience('',1.,1.)
        # Parent budget charges generated IDs, while response usage also
        # includes any returned auxiliary token from the original rescore.
        auxiliary=response.usage.completion_tokens-self._candidate_output_tokens(response)
        self.returned_budget.charge(auxiliary)
        self._decode_ledger.charge(auxiliary,False)
        response.extra['reference_proposal_component']='memory' if use_memory else 'original'
        response.extra['reference_reasoning_anchor_tokens']=anchor
        response.extra['reference_density_scope']='response suffix conditioned on retained original reasoning'
        return response

    async def _density_score(self,model,prefix,response,offset=0):
        usage=_Usage();started=time.monotonic()
        try:
            scores,_=await model._score_under_base(prefix,response.completion_token_ids[offset:],usage)
        finally:
            elapsed=time.monotonic()-started
            self._density_wall_sec+=elapsed;self._proposal_spent_sec+=elapsed
        self._density_requests+=1
        self.returned_budget.charge(usage.completion_tokens)
        self._decode_ledger.charge(usage.completion_tokens,False)
        self._aux_responses.append(LLMResponse(content='original-reference density score',
            model_name=model.model_name,usage=UsageInfo(prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,cache_tokens=usage.cache_tokens,cost_usd=0.)))
        return scores

    async def _prepare_action_density(self,chat,prompt,current,proposed):
        anchor=proposed.extra.get('reference_reasoning_anchor_tokens',0)
        pc=math.fsum(current.extra['target_logprobs'][anchor:])
        model=chat._model
        if not self._proposal_guide or self._experience_proposal_weight==0:
            pp=math.fsum(proposed.extra['target_logprobs'][anchor:])
            mc,mp=pc,pp
        else:
            if proposed.extra['reference_proposal_component']=='memory':
                memory_prefix=proposed.prompt_token_ids
                mp=math.fsum(proposed.extra['dual_logprobs']['proposal_logprobs'][anchor:])
                # A primary completed over several blocks carries its last
                # partial response in prompt_token_ids. Recover the common
                # public chat prefix before scoring the FULL alternative.
                offset=(current.extra.get('context_budget') or {}).get('continuation_prefix_tokens',0)
                original_prefix=current.prompt_token_ids[:-offset] if offset else current.prompt_token_ids
                original_prefix=original_prefix+current.completion_token_ids[:anchor]
                original_scores=await self._density_score(model,original_prefix,proposed,anchor)
                pp=math.fsum(original_scores)
                proposed.extra['target_logprobs']=current.extra['target_logprobs'][:anchor]+original_scores
            else:
                pp=math.fsum(proposed.extra['target_logprobs'][anchor:])
                messages=list(chat.messages)+[dict(role='user',content=prompt+self._proposal_guide)]
                ids=model.tokenizer.encode(render_qwen_chat(messages),add_special_tokens=False).ids
                memory_prefix,_=model._fit_prompt_ids(ids,context_limit=model.max_input_tokens,max_new_tokens=model.max_tokens)
                memory_prefix=memory_prefix+current.completion_token_ids[:anchor]
                mp=math.fsum(await self._density_score(model,memory_prefix,proposed,anchor))
            mc=math.fsum(await self._density_score(model,memory_prefix,current,anchor))
        self._action_density=dict(p0_current=pc,p0_proposed=pp,qm_current=mc,qm_proposed=mp)

    def _action_log_ratio(self,current,proposed,values):
        potentials=[binary_success_log_potential(v,self._public_value_lambda) for v in values] if self._reference_value_tilt=='binary_success_mgf' else [self._public_value_lambda*v for v in values]
        ratio=reference_acceptance_ratio(**self._action_density,value_current=potentials[0],
            value_proposed=potentials[1],reward_lambda=1.,
            weight=self._experience_proposal_weight)
        self._event('original_reference_density_comparison',**self._action_density,
            mixture_weight=self._experience_proposal_weight,
            sampled_component=proposed.extra['reference_proposal_component'],
            value_tilt=self._reference_value_tilt,public_log_potentials=potentials,
            frozen_original_reasoning_tokens=proposed.extra.get('reference_reasoning_anchor_tokens',0),
            log_acceptance_ratio=ratio,mixture_density_used=True,
            density_requests_so_far=self._density_requests)
        return ratio

    async def run(self,instruction,environment,context):
        try:return await super().run(instruction,environment,context)
        finally:
            self._event('original_reference_density_summary',requests=self._density_requests,
                separately_scored_wall_sec=self._density_wall_sec,
                mixture_weight=self._experience_proposal_weight,
                reference='original_policy',exact_global_sample_claim=False)
