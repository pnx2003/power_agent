"""Budgeted experience ablations; public review is outside any MH target."""

from collections import Counter
import hashlib
import json
import math
import re

from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo

from power_agent.artifact_mcmc_power import ArtifactCheckpoint, ArtifactMCMCPower
from power_agent.compiled_training_experience import instruction_terms
from power_agent.experience_token_power import ExperienceDualLogprobLLM, ExperienceTokenPower
from power_agent.power_review import (
    REVIEW_SYSTEM, ReviewResponseError, review_evidence, validate_review,
)


async def _json_call(model, system, payload, *, seed, timeout, max_tokens):
    """Short non-thinking reviewer; keep billed usage on invalid/truncated JSON."""
    response = await model._client.post(
        model.api_base.rstrip('/').removesuffix('/v1')+'/v1/chat/completions',
        timeout=timeout, json=dict(model=model.model_name.removeprefix('openai/'),
            temperature=0, seed=seed, max_tokens=max_tokens,
            chat_template_kwargs={'enable_thinking': False},
            response_format={'type': 'json_object'},
            messages=[dict(role='system', content=system),
                      dict(role='user', content=json.dumps(payload, ensure_ascii=False))]))
    response.raise_for_status()
    data = response.json()
    usage, choice = data.get('usage', {}), data['choices'][0]
    if choice.get('finish_reason') == 'length':
        raise ReviewResponseError('Review generation was truncated', usage)
    try:
        review = json.loads(choice['message']['content'])
    except (ValueError, TypeError) as error:
        raise ReviewResponseError('Review returned invalid JSON', usage) from error
    return review, usage


class TotalDecodeExhausted(TimeoutError):
    """Finish with the retained live artifacts, including at budget boundaries."""


class ReturnedTokenBudget:
    def __init__(self, limit):
        if not isinstance(limit, int) or limit < 1:
            raise ValueError('total token limit must be a positive integer')
        self.limit, self.used = limit, 0

    def allowance(self, requested):
        remaining = self.limit-self.used
        if remaining <= 0:
            raise TotalDecodeExhausted('total_returned_decode_limit')
        return min(requested, remaining)

    def charge(self, tokens):
        if not isinstance(tokens, int) or tokens < 0:
            raise ValueError('returned token count must be nonnegative')
        self.used += tokens
        if self.used > self.limit:
            raise RuntimeError('backend exceeded requested total token budget')


class DiagnosticExperienceLLM(ExperienceDualLogprobLLM):
    async def _generate_suffix_at_temperature(self, prefix_ids, max_new_tokens, usage, temperature):
        allowance = self.returned_budget.allowance(max_new_tokens)
        result = await super()._generate_suffix_at_temperature(
            prefix_ids, allowance, usage, temperature)
        self.returned_budget.charge(len(result[0]))
        return result


def relevant_lessons(record, observed_output, limit=3):
    """Rank source-grounded conditions against public state; no value claims."""
    query = instruction_terms(observed_output)
    if not query:
        return []
    ranked = []
    for lesson in record.get('grounded_lessons', []):
        condition = instruction_terms(lesson['condition'])
        overlap = set(query).intersection(condition)
        # Requiring two condition terms reduces matches on generic 'file'.
        if len(overlap) < 2:
            continue
        score = len(overlap)/math.sqrt(max(1, sum(condition.values())))
        ranked.append((score, lesson))
    return [lesson for _, lesson in sorted(ranked, key=lambda row:row[0], reverse=True)[:limit]]


class DiagnosticExperiencePower(ExperienceTokenPower):
    LLM_CLASS = DiagnosticExperienceLLM

    def __init__(self, *args, diagnostic_arm='guide', total_token_limit=65536,
                 repeated_action_limit=8, public_review_limit=2,
                 public_review_max_tokens=2048, **kwargs):
        if diagnostic_arm not in ('base', 'guide', 'mh', 'feedback'):
            raise ValueError('unknown diagnostic arm')
        self.diagnostic_arm = diagnostic_arm
        self.returned_budget = ReturnedTokenBudget(int(total_token_limit))
        self.repeated_action_limit = int(repeated_action_limit)
        self.public_review_limit = int(public_review_limit)
        self.public_review_max_tokens = int(public_review_max_tokens)
        if min(self.repeated_action_limit, self.public_review_max_tokens) < 1 or self.public_review_limit < 0:
            raise ValueError('invalid stop/review configuration')
        super().__init__(*args, **kwargs)
        self._llm.returned_budget = self.returned_budget
        if self.diagnostic_arm != 'mh':
            self._mcmc_steps = 0  # Parent construction requires positive configured steps.
        self._loop_counts = Counter()
        self._loop_stop = False
        self._public_reviews = 0
        self._aux_responses = []
        self._live_record = {}

    def version(self):
        return '2026.10.06.1-v78'

    def _sampling_target(self):
        return ('bounded_frozen_guide_power' if self.diagnostic_arm == 'mh'
                else 'bounded_single_policy_with_public_review' if self.diagnostic_arm == 'feedback'
                else 'bounded_single_policy')

    def _require_sampling_budget(self, boundary):
        super()._require_sampling_budget(boundary)
        if self._loop_stop:
            raise TotalDecodeExhausted('repeated_identical_action_and_public_output')
        if len(getattr(getattr(self, '_retained', None), 'turns', [])) >= self._max_episodes:
            raise TotalDecodeExhausted('retained_action_turn_limit')
        if self.returned_budget.used >= self.returned_budget.limit:
            raise TotalDecodeExhausted('total_returned_decode_limit')

    async def _run_agent_loop(self, initial_prompt, chat, original_instruction=''):
        instruction = original_instruction or initial_prompt
        from power_agent.reference_context import normalized
        self._live_record = self._experience_context.records[normalized(instruction)]
        self._event('diagnostic_configuration', arm=self.diagnostic_arm,
            total_token_limit=self.returned_budget.limit,
            repeated_action_limit=self.repeated_action_limit,
            effective_mcmc_steps=self._mcmc_steps,
            public_review_limit=self.public_review_limit,
            public_review_max_tokens=self.public_review_max_tokens,
            hidden_reward_used=False, true_reward_advantage_claim=False)
        if self.diagnostic_arm in ('base', 'feedback'):
            self._experience_selection = []
            self._llm.configure_experience('', self._fixed_alpha, self._experience_beta)
            return await ArtifactMCMCPower._run_agent_loop(self, initial_prompt, chat, instruction)
        return await super()._run_agent_loop(initial_prompt, chat, instruction)

    def _with_live_experience(self, prompt, turns, *, log_event):
        if self.diagnostic_arm == 'feedback' and turns:
            lessons = relevant_lessons(self._live_record, turns[-1].terminal_output)
            if lessons:
                guide = '\n\nConditional training experience; verify applicability to live state:\n'
                guide += '\n'.join(f"If {l['condition']}: {l['action']}" for l in lessons)
                prompt += guide
                if log_event:
                    self._event('live_experience_selection', retained_sample_ids=[t.sample_id for t in turns],
                        conditions=[l['condition'] for l in lessons], guide_chars=len(guide),
                        evidence_source='frozen_grounded_training_lessons', used_reward=False)
        return prompt

    def _context_for_state(self, root_chat, root_prompt, turns):
        chat, prompt, pending = super()._context_for_state(root_chat, root_prompt, turns)
        prompt = self._with_live_experience(prompt, turns, log_event=True)
        return chat, prompt, pending

    async def _handle_llm_interaction(self, chat, prompt, original_instruction='', session=None):
        if self.diagnostic_arm == 'feedback' and self._publishing:
            # The recorded prompt includes both retrieved lessons and any public
            # evidence-review feedback added during sampling.
            prompt = self._selected_state.turns[self._publish_index].input_prompt
        return await super()._handle_llm_interaction(chat, prompt, original_instruction, session)

    async def _save_checkpoint(self, branches, index, session, sample_id):
        if self.diagnostic_arm != 'mh' and sample_id != 0:
            # No forks: keep actual process state, omit unnecessary filesystem commits.
            cwd = self._retained_checkpoints[-1].cwd
            return ArtifactCheckpoint(None, cwd, sample_id)
        return await super()._save_checkpoint(branches, index, session, sample_id)

    async def _completion_review(self, turn):
        limit = self.returned_budget.allowance(self.public_review_max_tokens)
        model = self._llm
        evidence = review_evidence('live', list(self._retained.turns)+[turn])
        self._public_reviews += 1
        try:
            review, usage = await _json_call(model, REVIEW_SYSTEM,
                dict(task=self._task_instruction, candidate=evidence, semantic_contract={}),
                seed=self._sampling_seed+90000+self._public_reviews,
                timeout=min(120, max(.1, self._sampling_deadline-__import__('time').monotonic())),
                max_tokens=limit)
        except ReviewResponseError as error:
            review, usage = dict(status='uncertain', findings=[], numeric_checks=[],
                                 error=str(error)), error.usage
        self.returned_budget.charge(int(usage.get('completion_tokens', 0)))
        self._aux_responses.append(LLMResponse(content=json.dumps(review), model_name=model.model_name,
            usage=UsageInfo(prompt_tokens=int(usage.get('prompt_tokens', 0)),
                completion_tokens=int(usage.get('completion_tokens', 0)),
                cache_tokens=int((usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0)), cost_usd=0.)))
        review = validate_review(review, self._task_instruction, evidence)
        self._event('public_completion_review', review=review, usage=usage,
                    hidden_tests_used=False, sampled_action_value_claim=False)
        return review

    async def _advance_turn_in_branch(self, turn, session, pending_completion, **kwargs):
        observation, pending, terminal = await super()._advance_turn_in_branch(
            turn, session, pending_completion, **kwargs)
        if not kwargs.get('record_transition', True):
            return observation, pending, terminal
        commands = '\n'.join(c.keystrokes for c in turn.commands if c.keystrokes.strip())
        if (commands and session is self._incumbent_session
                and not turn.timeout_occurred and not turn.complete):
            signature = hashlib.sha256((commands+'\n'+re.sub(r'\s+', ' ', turn.terminal_output)).encode()).hexdigest()
            self._loop_counts[signature] += 1
            if self._loop_counts[signature] >= self.repeated_action_limit:
                self._loop_stop = True
                self._event('repeated_action_stop_requested', occurrences=self._loop_counts[signature],
                            signature=signature, signal='identical_commands_and_public_output')
        if (self.diagnostic_arm == 'feedback' and turn.complete and not turn.timeout_occurred
                and self._public_reviews < self.public_review_limit):
            try:
                review = await self._completion_review(turn)
            except TotalDecodeExhausted:
                raise
            except Exception as error:
                self._event('public_completion_review_unavailable', error_type=type(error).__name__,
                            message=str(error), policy='retain_live_result')
                return observation, pending, terminal
            grounded = [f for f in review['findings'] if f.get('requirement_quote_verified')]
            if review['status'] == 'needs_work' and grounded:
                feedback = ('\n\nPublic evidence review found a potential requirement mismatch. '
                    'Check the original task and live artifacts, then run a small public check or repair. '
                    'Preserve working parts; this reviewer can be wrong.\n'+json.dumps(grounded))
                observation += feedback
                turn.complete = False
                pending = terminal = False
                turn.observation, turn.pending_completion_after, turn.terminal = observation, pending, terminal
                self._event('public_completion_reopened', sample_id=turn.sample_id, findings=grounded)
        return observation, pending, terminal

    async def _search_saved(self, branches, root_chat, root_prompt, hostname, session, responses):
        try:
            return await super()._search_saved(branches, root_chat, root_prompt, hostname, session, responses)
        finally:
            responses.extend(self._aux_responses)
            self._aux_responses.clear()

    async def run(self, instruction, environment, context):
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata = dict(context.metadata or {})
            context.metadata['v78_diagnostic'] = dict(arm=self.diagnostic_arm,
                returned_decode_tokens=self.returned_budget.used, total_token_limit=self.returned_budget.limit,
                public_review_calls=self._public_reviews, repeated_action_stop=self._loop_stop,
                hidden_reward_used=False, exact_power_sample_claim=False,
                cost_scope='returned actor/proposal/reviewer generation; prefill, tools and lost requests separate')
            self._event('v78_run_summary', **context.metadata['v78_diagnostic'])
