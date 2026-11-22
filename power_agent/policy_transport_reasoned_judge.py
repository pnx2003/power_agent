"""A bounded reasoned ordinal judge with charged abstention and original policy."""
import time
from dataclasses import dataclass

from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo
from power_agent.original_reference_hard_transport import OriginalReferenceHardTransport
from power_agent.sampling_cost import DecodeLedger


@dataclass
class ReasonedJudgeLedger(DecodeLedger):
    critic_tokens:int=0

    def remaining(self):
        credit=super().remaining()
        return None if credit is None else max(0,credit-self.critic_tokens)

    def summary(self):
        out=super().summary();out.update(critic_generated_tokens=self.critic_tokens,
            optional_credit_includes_critic=True);return out


class JudgeAbstention(Exception):
    pass


def parse_reasoned_choice(text,finish_reason):
    if finish_reason.get('type')=='length' or '</think>' not in text:return None
    final=text.rsplit('</think>',1)[1].strip()
    return final if final in ('A','B') else None


class PolicyTransportReasonedJudge(OriginalReferenceHardTransport):
    def __init__(self,*args,reasoned_critic_tokens=4096,**kwargs):
        super().__init__(*args,**kwargs)
        self._reasoned_critic_tokens=int(reasoned_critic_tokens)
        if self._reasoned_critic_tokens<1:raise ValueError('positive reasoned critic cap required')
        old=self._decode_ledger
        self._decode_ledger=ReasonedJudgeLedger(old.proposal_multiplier,old.incumbent_tokens,
            old.proposal_tokens,old.proposal_token_limit)
        self._action_overhead_tokens=self._reasoned_critic_tokens

    def version(self):return '2026.10.11-research-original-completion-reasoned-judge1'

    def _sampling_target(self):
        return super()._sampling_target()+'; bounded T0 reasoned ordinal judge, invalid verdict retains primary with returned usage charged'

    async def _prepare_exact_comparison(self,current,proposed):
        prompt=self._value_prompt(current)
        if prompt in self._public_values:return
        self._require_sampling_budget('before_reasoned_ordinal_comparison')
        # Keep identical public information and canonical order; activate the
        # critic's own reasoning instead of forcing an empty thinking segment.
        assert prompt.endswith('<think>\n</think>\n\n')
        reasoned_prompt=prompt.removesuffix('</think>\n\n')
        available=self.returned_budget.limit-self.returned_budget.used-self._mh_finishing_reserve_tokens
        credit=self._decode_ledger.remaining()
        maximum=min(self._reasoned_critic_tokens,available)
        if credit is not None:maximum=min(maximum,credit)
        if maximum<=0:raise JudgeAbstention('no_optional_critic_credit')
        prefix=self._llm.tokenizer.encode(reasoned_prompt,add_special_tokens=False).ids
        self._event('reasoned_critic_input',scoring_prompt=reasoned_prompt,maximum_new_tokens=maximum,
            temperature=0.,requested_token_logprobs=False,hidden_reward_used_online=False)
        self._critic_requests+=1;started=time.monotonic()
        try:
            response=await self._llm._client.post(
                self._llm.api_base.rstrip('/').removesuffix('/v1')+'/generate',
                timeout=min(self._action_score_timeout_sec,max(.1,self._sampling_deadline-time.monotonic())),
                json=dict(input_ids=[prefix],return_logprob=False,sampling_params=dict(
                    max_new_tokens=maximum,temperature=0.,top_p=1.,top_k=-1,
                    sampling_seed=self._sampling_seed)))
        finally:
            elapsed=time.monotonic()-started
            self._critic_wall_seconds+=elapsed;self._proposal_spent_sec+=elapsed
        response.raise_for_status();row=response.json()[0];meta=row['meta_info']
        output=meta['completion_tokens'];inputs=meta['prompt_tokens'];cached=meta.get('cached_tokens',0)
        # Charge all returned thinking, including truncated/invalid judgments.
        self.returned_budget.charge(output);self._decode_ledger.critic_tokens+=output
        self._critic_prompt_tokens+=inputs;self._critic_completion_tokens+=output
        text=row['text'];choice=parse_reasoned_choice(text,meta['finish_reason'])
        self._aux_responses.append(LLMResponse(content=text,model_name=self._llm.model_name,
            usage=UsageInfo(prompt_tokens=inputs,completion_tokens=output,cache_tokens=cached,cost_usd=0.)))
        self._event('reasoned_critic_returned',choice=choice,verdict_valid=choice is not None,
            finish_reason=meta['finish_reason'],prompt_tokens=inputs,completion_tokens=output,cached_tokens=cached,
            critic='bounded_reasoned_A_B_verdict',temperature=0.,score_semantics='ordinal verdict, not calibrated success probability')
        if choice is None:raise JudgeAbstention('truncated_or_invalid_reasoned_verdict')
        self._public_values[prompt]=1. if choice=='A' else 0.

    async def _prepare_action_comparison(self,*args):
        try:return await super()._prepare_action_comparison(*args)
        except JudgeAbstention as error:
            self._pair_values=[1.,0.]
            self._delayed_stage1_passed=False;self._delayed_stage1_log_ratio=-1e300
            self._delayed_stage1_log_uniform=0.
            self._event('reasoned_critic_abstention',reason=str(error),primary_retained=True,
                returned_usage_already_charged=True)
            return False
