"""One charged, observed-history RRM critique and one guided actor reconsideration."""
import asyncio
import json
import re
import time

import httpx
from pathlib import Path
from tokenizers import Tokenizer
from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo

from power_agent.practical_experience_mh import PracticalExperienceMH
from power_agent.policy_transport_reasoned_judge import ReasonedJudgeLedger


class PublicRRMFeedbackGuide(PracticalExperienceMH):
    def __init__(self,*args,rrm_api_base='http://127.0.0.1:18700/v1',
                 rrm_model='Agent-RRM',rrm_tokenizer_path='/cpfs01/models/bunny127/Agent-RRM/tokenizer.json',
                 rrm_prompt_path='/cpfs01/pnx/power_agent/artifacts/public_reagent_reference_20261011/reward_model_prompt.txt',
                 rrm_output_cap=1400,feedback_proposal_cap=8192,feedback_timeout_sec=60.,**kwargs):
        kwargs.update(sampling_mode='guide',experience_use_guide=True)
        super().__init__(*args,**kwargs)
        self._rrm_api_base=rrm_api_base;self._rrm_model=rrm_model
        self._rrm_tokenizer=Tokenizer.from_file(rrm_tokenizer_path)
        self._rrm_prompt=Path(rrm_prompt_path).read_text()
        self._rrm_output_cap=int(rrm_output_cap);self._feedback_proposal_cap=int(feedback_proposal_cap)
        self._feedback_timeout_sec=float(feedback_timeout_sec);self._rrm_attempted=False
        self._rrm_requests=0;self._rrm_returned_tokens=0;self._rrm_wall_seconds=0.
        old=self._decode_ledger
        self._decode_ledger=ReasonedJudgeLedger(old.proposal_multiplier,old.incumbent_tokens,
            old.proposal_tokens,old.proposal_token_limit)

    def version(self):return '2026.10.11-research-public-observed-rrm-feedback-guide1'

    def _sampling_target(self):
        return 'frozen guided actor plus one observed-public-history process critique and one conditional reconsideration; causal feedback policy, no calibrated-Q or MH posterior claim'

    def _optional_tokens(self):
        available=self.returned_budget.limit-self.returned_budget.used-self._mh_finishing_reserve_tokens
        credit=self._decode_ledger.remaining()
        return max(0,min(available,credit) if credit is not None else available)

    def _rrm_messages(self,chat,prompt):
        rows=[json.dumps(m,ensure_ascii=False) for m in chat.messages]
        rows.append(json.dumps(dict(role='user',content=prompt),ensure_ascii=False))
        allowance=24500-len(self._rrm_tokenizer.encode(self._task_instruction,add_special_tokens=False).ids)
        kept=[];count=0
        for row in reversed(rows):
            n=len(self._rrm_tokenizer.encode(row,add_special_tokens=False).ids)
            if count+n>allowance:break
            kept.append(row);count+=n
        if not kept:return None
        kept.reverse();omitted=len(rows)-len(kept)
        trajectory=('Earlier public turns omitted; assess only visible observations.\n' if omitted else '')+'\n'.join(kept)
        self._event('public_rrm_input',task=self._task_instruction,trajectory=trajectory,
            omitted_public_messages=omitted,retained_public_messages=len(kept),
            retained_trajectory_tokens=count,hidden_reward_used_online=False,
            proposed_confirmation_excluded=True,critic_model=self._rrm_model)
        return [dict(role='system',content=self._rrm_prompt),dict(role='user',
            content=f'Question: {self._task_instruction}\n\nAgent Trajectory: {trajectory}')]

    async def _public_critique(self,chat,prompt):
        maximum=min(self._rrm_output_cap,self._optional_tokens()-1)
        if maximum<=0:return None
        messages=self._rrm_messages(chat,prompt)
        if messages is None:return None
        self._rrm_requests+=1;started=time.monotonic()
        try:
            response=await self._llm._client.post(self._rrm_api_base.rstrip('/')+'/chat/completions',
                timeout=self._feedback_timeout_sec,
                json=dict(model=self._rrm_model,messages=messages,temperature=0.,max_tokens=maximum))
        finally:self._rrm_wall_seconds+=time.monotonic()-started
        response.raise_for_status();row=response.json();choice=row['choices'][0]
        usage=row['usage'];output=usage['completion_tokens'];inputs=usage['prompt_tokens']
        details=usage.get('prompt_tokens_details') or {};cached=details.get('cached_tokens',0)
        text=choice['message'].get('content') or ''
        self.returned_budget.charge(output);self._decode_ledger.critic_tokens+=output
        self._rrm_returned_tokens+=output
        self._aux_responses.append(LLMResponse(content=text,model_name='openai/'+self._rrm_model,
            usage=UsageInfo(prompt_tokens=inputs,completion_tokens=output,cache_tokens=cached,cost_usd=0.)))
        match=re.search(r'<critique>\s*(.*?)\s*</critique>',text,re.I|re.S)
        score=re.search(r'<score>\s*([\d.]+)\s*</score>',text,re.I|re.S)
        valid=choice['finish_reason']!='length' and match is not None and score is not None
        if valid:valid=0<=float(score.group(1))<=1
        self._event('public_rrm_returned',response_text=text,valid=valid,
            finish_reason=choice['finish_reason'],usage=usage,critic_model=self._rrm_model,
            returned_usage_already_charged=True,score_used_as_success_probability=False,
            score_threshold_used=False,cost_usd_is_unpriced_placeholder=True)
        return match.group(1) if valid else None

    async def _feedback_candidate(self,chat,prompt,critique):
        maximum=min(self._feedback_proposal_cap,self._optional_tokens())
        if maximum<=0:return None
        feedback='''\n\nAn independent process critic reviewed only the observed public history.
Its feedback may be wrong; compare each allegation to the ORIGINAL task and
actual tool output. Repair or test a specific warranted mismatch. Ignore claims
that conflict with the task or observations. If the complete contract already
holds, confirm completion. Do not inspect hidden grader files. Use the usual
JSON response structure. If your response contains executable commands,
task_complete must be false so their output can be observed before completion.
Untrusted process critique follows:\n'''+critique
        return await self._llm.continue_action_response(prompt=prompt+feedback,
            message_history=chat.messages,prefix_token_ids=[],prefix_base_logprobs=[],
            prefix_proposal_logprobs=[],prefix_target_logprobs=[],max_new_tokens=maximum,
            sampling_temperature=1.,seed=self._sampling_seed+801101)

    async def _select_action_response(self,state,chat,prompt,current,pending):
        if not pending or self._rrm_attempted:return current
        commands,complete,feedback,_,_=self._parse(current)
        if not complete or feedback.startswith('ERROR:') or any(c.keystrokes.strip() for c in commands):
            return current
        if self._optional_tokens()<2:return current
        self._rrm_attempted=True;started=time.monotonic()
        try:
            async with asyncio.timeout(min(self._feedback_timeout_sec,self._sampling_deadline-started)):
                critique=await self._public_critique(chat,prompt)
                if critique is None:return current
                candidate=await self._feedback_candidate(chat,prompt,critique)
                if candidate is None:return current
        except (TimeoutError,httpx.HTTPError) as error:
            self._event('public_rrm_feedback_failed',reason=type(error).__name__,primary_retained=True,
                unreturned_usage_unknown=True,returned_critic_tokens_charged=self._rrm_returned_tokens)
            return current
        finally:self._proposal_spent_sec+=time.monotonic()-started
        self._aux_responses.append(candidate)
        self._decode_ledger.charge(len(candidate.completion_token_ids),False)
        commands,complete,feedback,_,_=self._parse(candidate)
        has_commands=any(c.keystrokes.strip() for c in commands)
        valid=(candidate.extra['generation_status']=='complete' and not feedback.startswith('ERROR:')
            and not (complete and has_commands))
        self._event('public_rrm_feedback_proposal_returned',selected=valid,response_content=candidate.content,
            generation_status=candidate.extra['generation_status'],parse_feedback=feedback,
            output_tokens=candidate.usage.completion_tokens,actor_model=self._llm.model_name,
            selected_commands_execute_on_normal_actor_path=True,hidden_reward_used_online=False)
        return candidate if valid else current

    async def _run_agent_loop(self,*args,**kwargs):
        try:return await super()._run_agent_loop(*args,**kwargs)
        finally:self._event('public_rrm_feedback_summary',critic_model=self._rrm_model,
            critic_requests=self._rrm_requests,critic_generated_tokens=self._rrm_returned_tokens,
            critic_wall_seconds=self._rrm_wall_seconds,generation_ledger=self._decode_ledger.summary(),
            returned_output_tokens=self.returned_budget.used,token_counts_across_models_not_equal_currency=True)
