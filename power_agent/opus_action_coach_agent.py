"""One early, paid Opus instruction consumed by the native DIRECT actor."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import httpx
from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo

from power_agent.direct_action_reference_agent import DirectActionReferenceAgent


COACH_SYSTEM = '''You are a senior engineer reviewing a partially executed terminal task.
Use only the supplied task and observed state. Begin your response with the exact
next shell command to run, followed by at most two sentences explaining the next
implementation steps. Give one concrete direction that leads to the deliverable.
Stay under 200 response tokens. Avoid broad reconnaissance and repeated probes
when the observed state already supports an implementation. The actor will
execute commands and verify results itself; you cannot claim unobserved success.
Return plain text with no preamble or tool calls.'''


async def request_opus_plan(payload, *, max_tokens, timeout, event_hooks=None):
    connection = json.loads(Path('/root/.config/power-agent-claude/connection.json').read_text())
    started = time.monotonic()
    async with httpx.AsyncClient(trust_env=False, event_hooks=event_hooks or {}) as client:
        response = await client.post(connection['url'].rstrip('/') + '/v1/messages',
            headers={'x-api-key': connection['key'], 'anthropic-version': '2023-06-01'},
            json=dict(model='claude-opus-5-5', max_tokens=max_tokens,
                output_config=dict(effort='low'), system=COACH_SYSTEM,
                messages=[dict(role='user', content=json.dumps(payload, ensure_ascii=False))]),
            timeout=timeout)
        response.raise_for_status()
        body = response.json()
    # output_tokens already includes reasoning; adding thinking again would
    # double bill it. The private gateway's reported usage is retained verbatim.
    usage = body['usage']
    text = '\n'.join(block['text'] for block in body.get('content', []) if block['type'] == 'text')
    return dict(status='returned', model_requested='claude-opus-5-5', model_reported=body.get('model'),
        usage=usage, output_tokens=usage['output_tokens'],
        input_tokens=(usage['input_tokens'] + usage.get('cache_creation_input_tokens', 0)
            + usage.get('cache_read_input_tokens', 0)),
        reported_uncached_input_tokens=usage['input_tokens'],
        stop_reason=body.get('stop_reason'), text=text, seconds=time.monotonic()-started,
        max_output_tokens=max_tokens, reasoning_included_in_reported_output=True,
        provider_USD=None, at=datetime.now(timezone.utc).isoformat())


class OpusActionCoachAgent(DirectActionReferenceAgent):
    def __init__(self, *args, coach_arm='visible', coach_max_tokens=768, **kwargs):
        if coach_arm not in ('visible', 'withheld', 'baseline'):
            raise ValueError('Unknown coaching arm')
        self.coach_arm = coach_arm
        self.coach_max_tokens = int(coach_max_tokens)
        self.coach_records = []
        self._coach_consumed = False
        self._coach_instruction = ''
        super().__init__(*args, **kwargs)

    @classmethod
    def name(cls):
        return 'opus-action-coach-agent'

    def version(self):
        return '2026.10.13-round54-opus-coach-usage-bound'

    async def _advance_turn_in_branch(self, turn, session, pending_completion, **kwargs):
        observation, pending, terminal = await super()._advance_turn_in_branch(
            turn, session, pending_completion, **kwargs)
        if (self._coach_consumed or self.coach_arm == 'baseline' or terminal or pending
            or not kwargs.get('record_transition', True) or turn.timeout_occurred
            or not turn.commands or (turn.feedback and 'ERROR:' in turn.feedback)):
            return observation, pending, terminal
        self._coach_consumed = True
        remaining = self.returned_budget.limit-self.returned_budget.used
        clock = self._sampling_deadline-time.monotonic()
        if remaining < self.coach_max_tokens+2048 or clock < 65:
            record = dict(status='not_attempted_insufficient_actor_budget', feedback_visible=False)
        else:
            payload = dict(original_task=self._coach_instruction,
                last_executed_commands=[c.keystrokes for c in turn.commands],
                observed_terminal_output=turn.terminal_output[-16000:],
                actor_analysis=turn.analysis[-4000:], actor_plan=turn.plan[-4000:],
                remaining_all_model_output_tokens=remaining,
                remaining_actor_seconds=round(clock, 1))
            self._event('opus_coach_request', payload=payload, maximum_output_tokens=self.coach_max_tokens,
                output_budget_shared_with_actor=True, hidden_verifier_used=False)
            try:
                record = await request_opus_plan(payload, max_tokens=self.coach_max_tokens,
                    timeout=min(60, clock-5), event_hooks=getattr(self, 'coach_event_hooks', None))
            except httpx.HTTPError as error:
                # A lost response must not make its possible generation free.
                # Debit the requested ceiling without inventing measured usage.
                self.returned_budget.charge(self.coach_max_tokens)
                self._decode_ledger.charge(self.coach_max_tokens, False)
                record = dict(status='coach_request_unavailable', error_type=type(error).__name__,
                    error=str(error), feedback_visible=False, returned_usage_unknown=True,
                    output_budget_debited=self.coach_max_tokens,
                    possible_teacher_output_interval=[0, self.coach_max_tokens],
                    exact_teacher_output_verified=False)
            else:
                charge = record['output_tokens']
                self.returned_budget.charge(charge)
                self._decode_ledger.charge(charge, False)
                self._aux_responses.append(LLMResponse(content=record['text'],
                    model_name=record['model_reported'], usage=UsageInfo(
                        prompt_tokens=record['input_tokens'], completion_tokens=charge,
                        cache_tokens=record['usage'].get('cache_read_input_tokens', 0), cost_usd=0.)))
                record.update(feedback_visible=False, output_tokens_charged=charge,
                    no_action_tokens_or_density_fabricated=True)
                # An unfinished teacher response is not a complete instruction.
                if record['stop_reason'] == 'end_turn' and record['text'] and self.coach_arm == 'visible':
                    receipt = '\nOpus 5.5 next-step suggestion from the task and current observations:\n' + record['text']
                    turn.terminal_output = receipt+'\n\nObserved terminal state:\n'+turn.terminal_output
                    observation, pending, terminal = self._transition_after_turn(
                        turn, turn.terminal_output, pending_completion)
                    turn.observation = observation
                    turn.pending_completion_after = pending
                    turn.terminal = terminal
                    record.update(feedback_visible=True, receipt_text=receipt)
        record.update(sample_id=turn.sample_id, arm=self.coach_arm,
            generation_budget_debited_after=self.returned_budget.used)
        self.coach_records.append(record)
        self._event('opus_coach_response', **record)
        return observation, pending, terminal

    async def run(self, instruction, environment, context):
        self._coach_instruction = instruction
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata['opus_action_coach'] = dict(arm=self.coach_arm,
                consumed=self._coach_consumed, records=self.coach_records,
                stronger_teacher_capacity_disclosed=True, Fable_calls=0,
                teacher_output_and_time_share_actor_budget=True)
