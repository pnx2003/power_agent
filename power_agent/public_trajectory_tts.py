"""Whole-trajectory sampling with optional executable public completion audits.

The actor uses the ordinary Terminus2/LiteLLM path. Public candidate exports
are written inside agent.run, before Harbor invokes its benchmark verifier.
"""

import asyncio
from datetime import datetime, timezone
import json
import re
import time

from harbor.agents.terminus_2.terminus_2 import Command
from harbor.llms.base import ContextLengthExceededError, LLMResponse, OutputLengthExceededError
from litellm.exceptions import APIError
from research.agents.public_prefix_branch_smc_20260830 import _charge_response_usage

from power_agent.budgeted_terminus import BudgetedTerminus2
from power_agent.power_selection import clipped


AUDIT_SYSTEM = """You independently review a terminal agent's current solution.
Use the original task, actual commands and observed output. You do not have
reference answers or benchmark tests. Actor confidence is not correctness.
Review the meaning of the computation and whether the outputs derive from the
real task inputs. Check implementation, not just file existence or formatting.
If observations do not show the relevant current source/data, request commands
to inspect it. If a correctness claim lacks evidence, request a discriminating
executable check derived from the task. A printed 'PASS', a toy example or a
test repeating the implementation's assumptions does not establish correctness.
For numerical/statistical work, independently derive the relation to check
from public inputs and the requested model. For extraction/recovery, verify
coverage and that values came from original data. For performance, execute
the specified workload against the public baseline with repeated measurements.
These are general review principles, not reference solutions.
Do not read hidden grader files, /tests, reward files or reference solutions.
Inspection/check commands must preserve the solution and original inputs;
temporary scripts/data belong in a separate temporary location. Let the actor
make any repairs after seeing the checks. Do not substitute guessed values.
If you have identified a concrete implementation error, describe its repair
in concerns and return commands=[], so the actor performs the repair. Do not
return a command that overwrites deliverables or replaces the implementation.
When inspection_required=true and no concrete implementation error has been
identified, return a read-only inspection or a check writing only under /tmp.
When comparing a later revision, address earlier unresolved issues using new
observations. Accept only when relevant actual evidence supports the task.
Return JSON:
{"accept":false,"concerns":["specific concern"],
 "commands":[{"keystrokes":"command ending in newline\\n","duration":1}],
 "reason":"what the observed evidence does or does not establish"}.
Use at most four commands. On the first review, request at least one useful
inspection or executable check even if the actor claims existing tests passed.
Commands may be empty on later reviews when the available evidence suffices.
"""


def public_steps(steps, limit=100000):
    """Keep all executed steps when possible; omit private token/usage fields."""
    rows = []
    for step in steps:
        if step.source != 'agent':
            continue
        rows.append(dict(
            step=step.step_id, claim=clipped(step.message, 3000),
            commands=[clipped(c.arguments.get('keystrokes', ''), 12000)
                      for c in (step.tool_calls or []) if c.function_name == 'bash_command'],
            observed=[clipped(o.content or '', 12000)
                      for o in (step.observation.results if step.observation else [])],
        ))
    # Preserve early input inspection and the most recent implementation/checks.
    while len(rows) > 6 and len(json.dumps(rows, ensure_ascii=False)) > limit:
        del rows[2]
    if rows and len(json.dumps(rows, ensure_ascii=False)) > limit:
        allowance=max(500, limit//len(rows)//3)
        for row in rows:
            row['claim']=clipped(row['claim'], allowance)
            row['commands']=[clipped('\n'.join(row['commands']), allowance)]
            row['observed']=[clipped('\n'.join(row['observed']), allowance)]
    return rows


def parse_audit(content):
    try:
        data = parse_public_json(content)
    except json.JSONDecodeError:
        # Observed backend responses sometimes contain a valid fault list but
        # malformed long command JSON. Preserve the negative report without
        # ever accepting a solution or executing those malformed commands.
        prefix=re.match(r'^\s*(?:```json\s*)?\{\s*"accept"\s*:\s*false\s*,\s*"concerns"\s*:\s*', content)
        if prefix is None:
            raise
        concerns,_=json.JSONDecoder().raw_decode(content[prefix.end():])
        if not isinstance(concerns,list) or not concerns:
            raise
        data=dict(accept=False,concerns=concerns,commands=[],format_recovered=True,
                  reason='Recovered fault report from malformed review; no review commands executed')
    if type(data.get('accept')) is not bool or not isinstance(data.get('concerns'), list):
        raise ValueError('Audit must provide a boolean verdict and concern list')
    commands = data.get('commands', [])
    if not isinstance(commands, list) or len(commands) > 4:
        raise ValueError('Audit must provide at most four commands')
    for command in commands:
        if not isinstance(command.get('keystrokes'), str):
            raise ValueError('Audit command needs keystrokes')
        if command['keystrokes'] and not command['keystrokes'].endswith('\n'):
            raise ValueError('Audit commands must end in newline')
        command['duration'] = min(60, max(.1, float(command.get('duration', 1))))
    return data


def parse_public_json(content):
    from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser
    text, _=TerminusJSONPlainParser()._extract_json_content(content)
    return json.loads(text)


class PublicTrajectoryTTS(BudgetedTerminus2):
    def _init_llm(self, *args, **kwargs):
        llm=super()._init_llm(*args, **kwargs)
        self._returned_usage=[]
        extract=llm._extract_usage_info
        def tracked_extract(response):
            usage=extract(response)
            if usage is not None:
                self._returned_usage.append(usage)
            return usage
        # LiteLLM extracts usage before raising its length exception, while Chat
        # would otherwise miss these returned tokens. Requests are unchanged.
        llm._extract_usage_info=tracked_extract
        return llm

    def __init__(self, *args, candidate_id='0', executable_audit=False,
                 max_public_audits=6, audit_max_tokens=16384,
                 audit_token_budget=98304, audit_timeout_sec=300, **kwargs):
        self._candidate_id = str(candidate_id)
        self._executable_audit = bool(executable_audit)
        self._max_public_audits = int(max_public_audits)
        self._audit_max_tokens = int(audit_max_tokens)
        self._audit_token_budget = int(audit_token_budget)
        self._audit_timeout = float(audit_timeout_sec)
        super().__init__(*args, **kwargs)

    @classmethod
    def name(cls):
        return 'public-trajectory-tts'

    def version(self):
        return '2026.10.04.2'

    def _reset_per_run_state(self):
        super()._reset_per_run_state()
        self._public_audits = []
        self._audit_tokens = 0
        self._audit_calls = 0
        self._completion_accepted = False
        self._pending_audit_commands = False
        self._executed_audit_batches = 0
        self._returned_usage=[]

    def _event(self, event, **fields):
        with (self.logs_dir / 'public_audit_events.jsonl').open('a') as file:
            file.write(json.dumps(dict(event=event, at=datetime.now(timezone.utc).isoformat(),
                                       **fields), ensure_ascii=False)+'\n')

    async def _audit(self, chat, task, completion_claim):
        allowance = min(self._audit_max_tokens, self._audit_token_budget-self._audit_tokens)
        timeout = min(self._audit_timeout, self._sampling_deadline-time.monotonic())
        if allowance < 512 or timeout < 15:
            return None
        self._audit_calls += 1
        payload = dict(task=task, review_number=self._audit_calls,
                       inspection_required=self._executed_audit_batches==0,
                       executed_steps=public_steps(self._trajectory_steps),
                       proposed_completion=completion_claim,
                       previous_reviews_excerpt=clipped(json.dumps(self._public_audits,
                                                                   ensure_ascii=False), 24000))
        started = time.monotonic()
        truncated=False
        try:
            async with asyncio.timeout(timeout):
                response = await self._llm.call(
                    prompt=json.dumps(payload, ensure_ascii=False),
                    message_history=[dict(role='system', content=AUDIT_SYSTEM)],
                    max_tokens=allowance, temperature=.6,
                    extra_body={'chat_template_kwargs': {'enable_thinking': True}},
                    seed=2026107200+int(self._candidate_id)*104729+self._audit_calls,
                )
        except OutputLengthExceededError as error:
            truncated=True
            response=LLMResponse(content=error.truncated_response or '', usage=self._returned_usage[-1])
        # Charge returned usage before parsing, including malformed reviews.
        _charge_response_usage(chat, [response])
        chat._accumulate_rollout_details(response)
        self._api_request_times.append((time.monotonic()-started)*1000)
        self._audit_tokens += response.usage.completion_tokens
        self._event('public_audit_response', review_number=self._audit_calls,
                    content=response.content, reasoning=response.reasoning_content,
                    output_tokens=response.usage.completion_tokens)
        if truncated:
            self._event('public_audit_truncated', output_tokens=response.usage.completion_tokens,
                        audit_tokens=self._audit_tokens)
            raise ValueError('Public audit was truncated')
        decision = parse_audit(response.content)
        self._public_audits.append(decision)
        self._event('public_audit', review_number=self._audit_calls, decision=decision,
                    output_tokens=response.usage.completion_tokens,
                    reasoning=response.reasoning_content, audit_tokens=self._audit_tokens)
        return decision

    async def _handle_llm_interaction(self, chat, prompt, original_instruction='', session=None):
        result = await super()._handle_llm_interaction(chat, prompt, original_instruction, session)
        commands, complete, feedback, analysis, plan, response = result
        if self._completion_accepted and (not complete or any(c.keystrokes.strip() for c in commands)):
            self._completion_accepted=False
            self._executed_audit_batches=0
            self._event('accepted_review_invalidated_by_new_action')
        if not complete or not self._executable_audit or self._completion_accepted:
            return result
        # Review the state AFTER the actor's final write/check, not its predicted output.
        if any(c.keystrokes.strip() for c in commands):
            return commands, False, feedback, analysis, plan, response
        if self._audit_calls >= self._max_public_audits:
            self._event('audit_limit_reached', audit_tokens=self._audit_tokens)
            return result
        try:
            decision = await self._audit(chat, original_instruction, response.content)
        except (TimeoutError, ValueError, ContextLengthExceededError, APIError) as error:
            self._event('public_audit_failed', reason=type(error).__name__)
            return (commands, False, 'WARNINGS: Public review did not return a valid decision. '
                    'Perform a meaningful independent check against the task and actual inputs.',
                    analysis, plan, response)
        if decision is None:
            self._event('audit_budget_exhausted', audit_tokens=self._audit_tokens)
            return result
        inspect = [Command(keystrokes=c['keystrokes'], duration_sec=c['duration'])
                   for c in decision['commands'] if c['keystrokes'].strip()]
        # Concrete fault reports go back to the actor for repair. Their
        # suggested commands are not treated as independent test execution.
        if decision['concerns']:
            inspect=[]
        # A fresh check must run before a review can accept its outcome.
        if (decision['accept'] and not inspect and self._executed_audit_batches > 0):
            self._completion_accepted = True
            return result
        self._pending_audit_commands = bool(inspect)
        review = json.dumps(decision, ensure_ascii=False)
        return (inspect, False, 'WARNINGS: Independent public review: '+review+
                '\nUse the observed check results to address concrete issues; preserve correct work. '
                'Do not merely repeat a completion claim.', analysis, plan, response)

    async def _execute_commands(self, commands, session):
        audited=self._pending_audit_commands
        self._pending_audit_commands=False
        result=await super()._execute_commands(commands, session)
        if audited:
            self._executed_audit_batches += 1
            self._public_audits[-1]['observed_check_output']=result[1]
            self._event('public_audit_commands_executed', timeout=result[0], output=result[1])
        return result

    async def run(self, instruction, environment, context):
        try:
            await super().run(instruction, environment, context)
        finally:
            if self._returned_usage:
                context.n_input_tokens=sum(u.prompt_tokens for u in self._returned_usage)
                context.n_output_tokens=sum(u.completion_tokens for u in self._returned_usage)
                context.n_cache_tokens=sum(u.cache_tokens for u in self._returned_usage)
                cost=sum(u.cost_usd or 0 for u in self._returned_usage)
                context.cost_usd=cost or None
            # This file is exported before any benchmark verification begins.
            public = dict(candidate_id=self._candidate_id, task=instruction,
                          exported_at=datetime.now(timezone.utc).isoformat(),
                          actor='ordinary Terminus2/LiteLLM T=1 max_tokens=80000',
                          executable_audit=self._executable_audit,
                          review_accepted=self._completion_accepted,
                          stop_reason=getattr(self, '_stop_reason', 'not_started'),
                          declared_complete=bool(getattr(self, '_pending_completion', False)),
                          executed_steps=public_steps(self._trajectory_steps, limit=60000),
                          audits=self._public_audits,
                          audit_calls=self._audit_calls, audit_output_tokens=self._audit_tokens,
                          executed_audit_batches=self._executed_audit_batches,
                          returned_output_tokens=context.n_output_tokens,
                          usage_scope='all returned API usages including length-truncated calls; '
                                      'unreturned cancelled generation is unknown')
            path = self.logs_dir / 'public_candidate.json'
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(public, ensure_ascii=False, indent=2)+'\n')
            temporary.replace(path)
            context.metadata = dict(context.metadata or {})
            context.metadata['public_trajectory_tts'] = dict(
                candidate_id=self._candidate_id, executable_audit=self._executable_audit,
                audit_calls=self._audit_calls, audit_output_tokens=self._audit_tokens,
                review_accepted=self._completion_accepted, hidden_verifier_used_online=False,
                target='independent complete trajectories plus public evidence selection',
                exact_sequence_power_target=False)
