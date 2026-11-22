"""One isolated public-check proposal before an empty completion confirmation."""
import asyncio
import json
import time

import httpx

from power_agent.public_contract_audit_guide import PublicContractAuditGuide


PUBLIC_TEST_SYSTEM='''You are generating one compact public diagnostic action for a terminal agent.
Derive executable checks from the ORIGINAL task, independently of current results.
Test exact requested file contents, interfaces and numerical constraints using
explicit assertions where possible. Check behavior rather than only existence.
Do not infer correctness from previous assistant claims; none are provided.
Do not read hidden grader files or rewrite the solution during this diagnostic.
Temporary check scripts and ordinary public tests are allowed. Leave required
services running. Return JSON with analysis, plan, commands (each with keystrokes
ending in newline and duration in seconds), and task_complete:false. The commands
must perform at least one relevant check. Keep the check small and print failures
clearly so the original actor can repair the actual mismatch on its next turn.
Use exactly this response structure (replace the example with relevant checks):
{"analysis":"Check the original contract","plan":"Run a small executable test",
 "commands":[{"keystrokes":"python /tmp/public_contract_check.py\\n","duration":1.0}],
 "task_complete":false}'''


class PublicTestProposalGuide(PublicContractAuditGuide):
    def __init__(self,*args,public_audit_token_cap=4096,public_audit_timeout_sec=30.,**kwargs):
        super().__init__(*args,**kwargs)
        self._public_audit_token_cap=int(public_audit_token_cap)
        self._public_audit_timeout_sec=float(public_audit_timeout_sec)
        self._public_audit_attempted=False

    def version(self):return '2026.10.11-research-isolated-public-test-proposal-guide1'

    def _sampling_target(self):
        return 'frozen guided actor plus at most one public-task-only diagnostic proposal, then observed-feedback continuation; no MH or Gibbs invariance claim'

    async def _generate_public_audit(self,prompt):
        maximum=min(self._public_audit_token_cap,
            self.returned_budget.limit-self.returned_budget.used-self._mh_finishing_reserve_tokens)
        credit=self._decode_ledger.remaining()
        if credit is not None:maximum=min(maximum,credit)
        if maximum<=0:return None
        payload=dict(original_task=self._task_instruction,candidate_commands_already_executed=False)
        self._event('isolated_public_audit_input',payload=payload,system=PUBLIC_TEST_SYSTEM,
            maximum_new_tokens=maximum,previous_assistant_claims_included=False,
            hidden_reward_used_online=False)
        guide=self._llm.experience_guide
        self._llm.configure_experience('',1.,1.)
        try:
            return await self._llm.continue_action_response(prompt=json.dumps(payload,ensure_ascii=False),
                message_history=[dict(role='system',content=PUBLIC_TEST_SYSTEM)],prefix_token_ids=[],
                prefix_base_logprobs=[],prefix_proposal_logprobs=[],prefix_target_logprobs=[],
                max_new_tokens=maximum,sampling_temperature=1.,seed=self._sampling_seed+701101)
        finally:
            self._llm.configure_experience(guide,1.,1.)

    async def _select_action_response(self,state,chat,prompt,current,pending):
        if not pending or self._public_audit_attempted:return current
        commands,complete,feedback,_,_=self._parse(current)
        if not complete or feedback.startswith('ERROR:') or any(c.keystrokes.strip() for c in commands):
            return current
        self._public_audit_attempted=True;started=time.monotonic()
        try:
            async with asyncio.timeout(min(self._public_audit_timeout_sec,
                    self._sampling_deadline-time.monotonic())):
                candidate=await self._generate_public_audit(prompt)
        except (TimeoutError,httpx.HTTPError) as error:
            self._event('isolated_public_audit_failed',reason=type(error).__name__,
                unreturned_usage_unknown=True,primary_retained=True)
            return current
        finally:
            self._proposal_spent_sec+=time.monotonic()-started
        if candidate is None:return current
        self._aux_responses.append(candidate)
        self._decode_ledger.charge(len(candidate.completion_token_ids),False)
        commands,_,feedback,_,_=self._parse(candidate)
        valid=(candidate.extra['generation_status']=='complete' and not feedback.startswith('ERROR:')
            and any(c.keystrokes.strip() for c in commands))
        self._event('isolated_public_audit_returned',selected=valid,response_content=candidate.content,
            parse_feedback=feedback,generation_status=candidate.extra['generation_status'],
            output_tokens=candidate.usage.completion_tokens,candidate_tools_executed_during_generation=0,
            selected_commands_execute_on_normal_actor_path=True,hidden_reward_used_online=False)
        return candidate if valid else current
