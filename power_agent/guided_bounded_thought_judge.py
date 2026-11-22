"""Guided completion search with bounded thought and a charged A/B input echo."""
import time

from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo
from power_agent.guided_completion_reasoned_judge import GuidedCompletionReasonedJudge
from power_agent.policy_transport_reasoned_judge import JudgeAbstention
from power_agent.value_guided_experience_mh import normalized_success_score


class GuidedBoundedThoughtJudge(GuidedCompletionReasonedJudge):
    def __init__(self,*args,reasoned_critic_tokens=1024,**kwargs):
        super().__init__(*args,reasoned_critic_tokens=reasoned_critic_tokens,**kwargs)
        self._action_overhead_tokens=self._reasoned_critic_tokens+2

    def version(self):return '2026.10.11-research-guided-completion-bounded-thought-echo1'

    def _sampling_target(self):
        return 'frozen guided primary/proposal/future; completion-gated hard comparison using bounded critic thought then A/B input echo; no stationary Gibbs or calibrated-Q claim'

    def _charge_critic_row(self,row,phase):
        meta=row['meta_info'];output=meta['completion_tokens']
        inputs=meta['prompt_tokens'];cached=meta.get('cached_tokens',0)
        self.returned_budget.charge(output);self._decode_ledger.critic_tokens+=output
        self._critic_prompt_tokens+=inputs;self._critic_completion_tokens+=output
        self._aux_responses.append(LLMResponse(content=row['text'],model_name=self._llm.model_name,
            usage=UsageInfo(prompt_tokens=inputs,completion_tokens=output,cache_tokens=cached,cost_usd=0.)))
        self._event('bounded_thought_critic_returned',phase=phase,completion_tokens=output,
            prompt_tokens=inputs,cached_tokens=cached,finish_reason=meta['finish_reason'],
            response_text=row['text'],returned_usage_already_charged=True)

    async def _critic_post(self,payload,deadline):
        remaining=deadline-time.monotonic()
        if remaining<=0:raise TimeoutError('bounded thought critic deadline')
        self._critic_requests+=1;started=time.monotonic()
        try:
            response=await self._llm._client.post(
                self._llm.api_base.rstrip('/').removesuffix('/v1')+'/generate',
                timeout=remaining,json=payload)
        finally:
            elapsed=time.monotonic()-started
            self._critic_wall_seconds+=elapsed;self._proposal_spent_sec+=elapsed
        response.raise_for_status();return response.json()[0]

    async def _prepare_exact_comparison(self,current,proposed):
        prompt=self._value_prompt(current)
        if prompt in self._public_values:return
        self._require_sampling_budget('before_bounded_thought_comparison')
        available=self.returned_budget.limit-self.returned_budget.used-self._mh_finishing_reserve_tokens
        credit=self._decode_ledger.remaining()
        if credit is not None:available=min(available,credit)
        maximum=min(self._reasoned_critic_tokens,available-2)
        if maximum<=0:raise JudgeAbstention('no_optional_thought_and_echo_credit')
        assert prompt.endswith('<think>\n</think>\n\n')
        thought_prompt=prompt.removesuffix('</think>\n\n')
        tok=self._llm.tokenizer
        prefix=tok.encode(thought_prompt,add_special_tokens=False).ids
        deadline=min(self._sampling_deadline,time.monotonic()+self._action_score_timeout_sec)
        self._event('bounded_thought_critic_input',scoring_prompt=thought_prompt,
            maximum_new_tokens=maximum,echo_outputs_reserved=2,requested_token_logprobs=False,
            hidden_reward_used_online=False,temperature=0.)
        row=await self._critic_post(dict(input_ids=[prefix],return_logprob=False,
            sampling_params=dict(max_new_tokens=maximum,temperature=0.,top_p=1.,top_k=-1,
                sampling_seed=self._sampling_seed,stop=['</think>'])),deadline)
        self._charge_critic_row(row,'thought')
        # A length-capped thought is useful conditional context, not a verdict.
        # This is a new text-conditioned critic prefix, not native KV continuation.
        thought=row['text'].split('</think>',1)[0]
        echo_prompt=thought_prompt+thought+'</think>\n\n'
        prefix=tok.encode(echo_prompt,add_special_tokens=False).ids
        choices=[tok.encode(c,add_special_tokens=False).ids for c in 'AB']
        assert all(len(ids)==1 for ids in choices)
        scores=[]
        self._event('bounded_thought_echo_input',scoring_prompt=echo_prompt,
            transport='sequential_input_echo',thought_text_reencoded=True,
            thought_finish_reason=row['meta_info']['finish_reason'])
        for choice,ids in zip('AB',choices):
            row=await self._critic_post(dict(input_ids=[prefix+ids],return_logprob=True,
                logprob_start_len=[len(prefix)-1],sampling_params=dict(max_new_tokens=1,
                    temperature=1.,top_p=1.,top_k=-1,sampling_seed=self._sampling_seed)),deadline)
            self._charge_critic_row(row,'echo_'+choice)
            prefill=row['meta_info']['input_token_logprobs']
            assert prefill[-1][1]==ids[0]
            scores.append(prefill[-1][0])
        value=normalized_success_score(*scores);self._public_values[prompt]=value
        self._event('bounded_thought_critic_scored',value=value,log_choice_probabilities=scores,
            score_semantics='conditional A/B preference, not calibrated success probability',
            maximum_thought_output=maximum,total_critic_requests=3,hidden_reward_used_online=False)
