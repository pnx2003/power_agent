"""One charged task-only contract memo before the frozen experience actor starts."""
import json
import time

import httpx
from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo

from power_agent.practical_experience_mh import PracticalExperienceMH

PRECOMMIT_SYSTEM = '''Read the original task and select its most consequential
requirements for an agent about to start. Prioritize easily overlooked meaning,
preservation constraints, exact deliverables, and performance obligations.
Return JSON {"requirements":[{"task_quote":"a short exact nonempty substring
copied from the original task"}]}. Copy the text literally, including quote
characters; choose a shorter substring if a whole paragraph is unwieldy.
Do not paraphrase, add implementation advice, or invent requirements. Your
selection is a reminder of original requirements, not a solution or test result.
Do not inspect hidden graders. Keep the selection concise.'''


class TaskPrecommitGuide(PracticalExperienceMH):
    def __init__(self,*args,precommit_output_cap=1536,precommit_timeout_sec=45.,**kwargs):
        kwargs.update(sampling_mode='guide',experience_use_guide=True)
        super().__init__(*args,**kwargs)
        self._precommit_output_cap=int(precommit_output_cap)
        self._precommit_timeout_sec=float(precommit_timeout_sec)
        self._precommit_returned_tokens=0

    def version(self):return '2026.10.11-research-task-precommit-guide1'

    def _sampling_target(self):
        return 'task-only random contract memo then frozen guided actor; no RL, no MH invariance or oracle-Q claim'

    async def _compile_precommit(self,instruction):
        maximum=min(self._precommit_output_cap,
            self.returned_budget.limit-self.returned_budget.used-self._mh_finishing_reserve_tokens)
        if maximum<=0:return ''
        started=time.monotonic()
        try:
            response=await self._llm._client.post(self._llm.api_base.rstrip('/').removesuffix('/v1')+'/v1/chat/completions',
                timeout=self._precommit_timeout_sec,json=dict(
                    model=self._llm.model_name.removeprefix('openai/'),temperature=0.,
                    seed=self._sampling_seed+190101,max_tokens=maximum,
                    chat_template_kwargs={'enable_thinking':False},
                    messages=[dict(role='system',content=PRECOMMIT_SYSTEM),
                        dict(role='user',content=instruction)]))
            response.raise_for_status();row=response.json();choice=row['choices'][0]
        except (httpx.HTTPError,TimeoutError) as error:
            self._event('task_precommit_failed',reason=type(error).__name__,
                unreturned_usage_unknown=True,original_actor_retained=True)
            return ''
        usage=row['usage'];output=usage['completion_tokens'];inputs=usage['prompt_tokens']
        cache_details=usage.get('prompt_tokens_details')
        cached=(cache_details or {}).get('cached_tokens',0)
        content=choice['message'].get('content') or ''
        self.returned_budget.charge(output);self._precommit_returned_tokens+=output
        self._aux_responses.append(LLMResponse(content=content,model_name=self._llm.model_name,
            usage=UsageInfo(prompt_tokens=inputs,completion_tokens=output,cache_tokens=cached,cost_usd=0.)))
        parsed=None
        try:parsed=json.loads(content.strip().removeprefix('```json').removesuffix('```').strip())
        except json.JSONDecodeError:pass
        valid=isinstance(parsed,dict) and choice['finish_reason']!='length'
        requirements=parsed.get('requirements') if isinstance(parsed,dict) else None
        supported=[]
        if valid and isinstance(requirements,list):
            supported=[dict(task_quote=r['task_quote']) for r in requirements
                if isinstance(r,dict) and isinstance(r.get('task_quote'),str)
                and bool(r['task_quote']) and r['task_quote'] in instruction]
        valid=valid and bool(supported)
        self._event('task_precommit_returned',valid=valid,usage=usage,
            response_content=content,reasoning_content=choice['message'].get('reasoning_content'),
            finish_reason=choice['finish_reason'],wall_seconds=time.monotonic()-started,
            returned_usage_already_charged=True,task_only_input=True,
            compiler_thinking_enabled=False,
            compiler_cache_accounting_available=cache_details is not None,
            cache_tokens_zero_is_placeholder=cache_details is None,
            retained_requirements=supported,
            hidden_verifier_used_online=False,cost_usd_is_unpriced_placeholder=True)
        if not valid:return ''
        return '\n\nOriginal task requirements to keep in view throughout execution:\n'+json.dumps(dict(requirements=supported),ensure_ascii=False)

    async def _run_agent_loop(self,initial_prompt,chat,original_instruction=''):
        instruction=original_instruction or initial_prompt
        started=time.monotonic();original_budget=self._sampling_budget_sec
        memo=await self._compile_precommit(instruction)
        elapsed=time.monotonic()-started
        if original_budget is not None:
            self._sampling_budget_sec=max(.001,original_budget-elapsed)
        self._event('task_precommit_budget',compiler_elapsed_seconds=elapsed,
            total_sampling_budget_seconds=original_budget,
            actor_remaining_sampling_seconds=self._sampling_budget_sec,
            compiler_output_tokens=self._precommit_returned_tokens,
            whole_output_limit=self.returned_budget.limit,memo_attached=bool(memo))
        try:return await super()._run_agent_loop(initial_prompt+memo,chat,instruction)
        finally:self._sampling_budget_sec=original_budget
