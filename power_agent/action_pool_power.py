"""Bounded action-boundary resampling, with optional public-evidence tilting.

Candidates share one frozen chat context and never execute speculative tools.
The finite pool approximates a bounded rank tilt of the T=1 action policy;
it is deliberately NOT a sampler for the original global sequence p**alpha.
"""

import asyncio
import json
import math
import random
import time
from pathlib import Path

import httpx
from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo
from research.agents.public_prefix_branch_smc_20260830 import _charge_response_usage
from research.sampling.power_sampling import _Usage, render_qwen_chat

from power_agent.budgeted_terminus import BudgetedTerminus2
from power_agent.artifact_mcmc_power import SamplingBudgetExhausted
from power_agent.incremental_mcmc_power_smc import DualLogprobProposalLLM
from power_agent.power_selection import clipped
from power_agent.sampling_cost import DecodeLedger


def bounded_rank_weights(scores, beta=1.0, saturation_rank=.75):
    """SoftSat-shaped empirical ranks; ties receive the same weight.

    This is the simple bounded gain exp(beta*SoftSat(rank)), not the paper's
    additional mean-one clipping/consensus algorithm. Raw likelihood gaps
    cannot make the weight ratio exceed exp(beta).
    """
    ranks = [sum(other <= score for other in scores) / len(scores) for score in scores]
    return [math.exp(beta * (1 - (1 - min(rank / saturation_rank, 1)) ** 2))
            for rank in ranks]


def grounded_evidence_multipliers(decision, candidate_ids, requirements, observations):
    """References resolve to supplied task/observation text, never generated quotes."""
    result = {i: 1.0 for i in candidate_ids}
    requirement = decision.get('task_requirement_id')
    evidence = decision.get('terminal_observation_id')
    if (type(requirement) is not int or type(evidence) is not int
            or not 0 <= requirement < len(requirements)
            or not 0 <= evidence < len(observations)):
        return result
    decision['task_quote'] = requirements[requirement]
    decision['evidence_quote'] = observations[evidence]
    preferred = decision.get('preferred_candidate')
    if preferred in result:
        result[preferred] = 3.0
    for i in decision.get('contradicted_completion_candidates', []):
        if i in result:
            result[i] = .25
    return result


CRITIC_SYSTEM = """Compare proposed NEXT actions for a terminal agent using only
the user's task and already observed terminal output. Candidates have not been
executed. Check whether a proposal preserves the requested semantics, follows
the exact interfaces and conventions, and addresses observed failures. A claim
of success or an unexecuted command is not proof of success. Prefer an action
that obtains missing evidence over an unsupported completion declaration.
Choose the preferred NEXT ACTION from the supplied candidate IDs. A preference
does not assert that the action will succeed or that the whole task is solved.
For a non-completion action, assess whether the NEXT STEP is justified, NOT
whether the whole task is already solved. Inspecting relevant files, fixing an
observed compiler error, or running a missing check can be supported steps even
while the task is unfinished. Compare candidates' specific commands, not just
their confidence or length. For task_complete=true, assess the completion claim:
list its ID in contradicted_completion_candidates only if actual output
explicitly conflicts with a requirement. Missing verification alone is not a
contradiction. Prefer a proposal that performs a useful missing check over an
unsupported completion claim.
Do not invent reference answers, test results, or future observations. Cite BOTH
a supplied task_requirement_id and a supplied terminal_observation_id to
justify your preference/contradiction. These are zero-based IDs in the supplied
lists; use null when there is no relevant evidence. Candidate narratives are
not observations.
Do not rewrite quotations or judge a step unsupported simply because later
steps are still needed. Return JSON only:
{"preferred_candidate":1,"task_requirement_id":0,"terminal_observation_id":0,
"contradicted_completion_candidates":[],"reason":"brief comparison"}.
"""


class NativeT1ActionLLM(DualLogprobProposalLLM):
    """Use the SAME T=1 generation logprobs for p and q; no echo rescore."""

    async def call(self, prompt, message_history=None, logging_path=None, **kwargs):
        messages = list(message_history or []) + [{'role': 'user', 'content': prompt}]
        prompt_ids = self.tokenizer.encode(render_qwen_chat(messages), add_special_tokens=False).ids
        # Reserve the same allowance for all candidates, even if their decode
        # budgets differ. Otherwise truncation would change the conditional p.
        prompt_ids, removed = self._fit_prompt_ids(
            prompt_ids, context_limit=self.max_input_tokens, max_new_tokens=self.max_tokens)
        limit = min(self.max_tokens, int(kwargs.get('max_new_tokens', self.max_tokens)))
        self._rng.seed(int(kwargs.get('seed', 0)))
        usage = _Usage()
        ids, scores, _, stopped = await self._generate_suffix_at_temperature(
            prompt_ids, limit, usage, 1.)
        if not ids or len(scores) != len(ids) or not all(math.isfinite(s) for s in scores):
            raise RuntimeError('Missing aligned finite native T=1 generation scores')
        content, reasoning, status = self._generation_content(
            self.tokenizer.decode(ids, skip_special_tokens=False), stopped)
        extra = dict(generation_status=status, finish_reason='stop' if stopped else 'length',
                     score_source='same_T1_generation_p_equals_q',
                     base_score_requests=usage.base_score_requests,
                     context_budget=dict(truncated_prompt_tokens=removed),
                     dual_logprobs=dict(proposal_temperature=1.,
                                        proposal_logprobs=scores, base_logprobs=list(scores)))
        if logging_path is not None:
            Path(logging_path).write_text(json.dumps(extra))
        return LLMResponse(content=content, reasoning_content=reasoning,
                           model_name=self.model_name,
                           usage=UsageInfo(prompt_tokens=usage.prompt_tokens,
                                           completion_tokens=usage.completion_tokens,
                                           cache_tokens=usage.cache_tokens, cost_usd=0.),
                           prompt_token_ids=prompt_ids, completion_token_ids=ids,
                           logprobs=scores, extra=extra)


class ActionPoolPower(BudgetedTerminus2):
    def __init__(self, *args, pool_size=3, rank_beta=1., public_evidence=False,
                 proposal_token_multiplier=3., proposal_token_limit=65536,
                 proposal_budget_fraction=.2, candidate_timeout_sec=150,
                 critic_max_tokens=2048, sampling_seed=20261071, **kwargs):
        self._pool_size = int(pool_size)
        self._rank_beta = float(rank_beta)
        self._public_evidence = bool(public_evidence)
        self._proposal_multiplier = float(proposal_token_multiplier)
        self._proposal_limit = int(proposal_token_limit)
        self._proposal_fraction = float(proposal_budget_fraction)
        self._candidate_timeout = float(candidate_timeout_sec)
        self._critic_max_tokens = int(critic_max_tokens)
        self._sampling_seed = int(sampling_seed)
        if (self._pool_size < 1 or not 0 <= self._rank_beta <= 2
                or not 0 < self._proposal_fraction < 1 or self._candidate_timeout <= 0):
            raise ValueError('Invalid bounded action pool configuration')
        super().__init__(*args, **kwargs)

    @classmethod
    def name(cls):
        return 'action-pool-power'

    def version(self):
        return '2026.10.04.2'

    def _init_llm(self, llm_backend, model_name, temperature, collect_rollout_details,
                  llm_kwargs, api_base, **kwargs):
        options = dict(llm_kwargs or {})
        options.pop('native_generated_token_query', None)
        return NativeT1ActionLLM(model_name=model_name, api_base=api_base,
                                 alpha=1.01, proposal_temperature=1., mcmc_steps=0,
                                 block_count=1, sglang_dual_logprobs=False,
                                 collect_rollout_details=collect_rollout_details, **options)

    def _event(self, event, **values):
        row = dict(event=event, episode=self._n_episodes, **values)
        with (self.logs_dir / 'action_pool_events.jsonl').open('a') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')

    def _candidate(self, i, response):
        parsed = self._parser.parse_response(response.content)
        valid = ((response.extra or {}).get('generation_status') == 'complete'
                 and not parsed.error and bool(parsed.commands or parsed.is_task_complete))
        return dict(candidate_id=i, response=response, parsed=parsed, valid=valid,
                    log_likelihood=math.fsum(response.logprobs or []))

    async def _draw(self, chat, prompt, index, limit, primary):
        started = time.monotonic()
        remaining = self._sampling_deadline - started
        timeout = remaining if primary else min(
            remaining, self._candidate_timeout,
            self._proposal_fraction * self._sampling_budget_sec - self._optional_seconds)
        try:
            async with asyncio.timeout(timeout):
                response = await self._llm.call(
                    prompt, message_history=chat.messages, max_new_tokens=limit,
                    seed=self._sampling_seed + self._n_episodes * 997 + index * 53)
        except TimeoutError:
            self._event('generation_timeout', primary=primary,
                        returned_token_usage_unknown=True)
            if primary and time.monotonic() >= self._sampling_deadline:
                raise SamplingBudgetExhausted('primary_generation_deadline') from None
            raise
        # Charge before parsing/selecting, including every rejected candidate.
        self._ledger.charge(response.usage.completion_tokens, primary)
        _charge_response_usage(chat, [response])
        response.extra['action_pool_candidate'] = dict(episode=self._n_episodes,
                                                     candidate_id=index, primary=primary)
        chat._accumulate_rollout_details(response)
        self._api_request_times.append((time.monotonic() - started) * 1000)
        candidate = self._candidate(index, response)
        self._event('candidate_generated', candidate_id=index, valid=candidate['valid'],
                    output_tokens=response.usage.completion_tokens,
                    log_likelihood=candidate['log_likelihood'],
                    declared_complete=candidate['parsed'].is_task_complete,
                    wall_seconds=time.monotonic() - started)
        return candidate

    def _optional_time_left(self):
        return (time.monotonic() + 15 < self._sampling_deadline
                and self._optional_seconds < self._proposal_fraction * self._sampling_budget_sec)

    async def _critic(self, chat, task, observations, candidates):
        limit = min(self._critic_max_tokens, self._ledger.remaining())
        if limit < 512:
            return {}
        rows = [dict(candidate_id=c['candidate_id'],
                     action=clipped(c['response'].content, 12000)) for c in candidates]
        requirements = [s for s in task.split('\n\n') if s.strip()]
        observation_blocks = [s for s in observations.split('\n\n') if s.strip()]
        payload = dict(model=self._llm.model_name.removeprefix('openai/'),
                       temperature=0, max_tokens=limit,
                       chat_template_kwargs={'enable_thinking': False},
                       response_format={'type': 'json_object'},
                       messages=[dict(role='system', content=CRITIC_SYSTEM),
                                 dict(role='user', content=json.dumps(dict(
                                     task_requirements=[dict(id=i, text=s)
                                                        for i, s in enumerate(requirements)],
                                     terminal_observations=[dict(id=i, text=s)
                                                           for i, s in enumerate(observation_blocks)],
                                     candidates=rows), ensure_ascii=False))])
        timeout = min(60, self._sampling_deadline - time.monotonic(),
                      self._proposal_fraction * self._sampling_budget_sec - self._optional_seconds)
        result = await self._llm._client.post(
            self._llm.api_base + '/v1/chat/completions', json=payload, timeout=timeout)
        result.raise_for_status()
        data = result.json()
        u = data.get('usage', {})
        body = data['choices'][0]['message']['content'] or ''
        response = LLMResponse(content=body, model_name=self._llm.model_name,
                               usage=UsageInfo(prompt_tokens=u.get('prompt_tokens', 0),
                                               completion_tokens=u.get('completion_tokens', 0),
                                               cache_tokens=(u.get('prompt_tokens_details') or {}).get(
                                                   'cached_tokens', 0), cost_usd=0.))
        self._ledger.charge(response.usage.completion_tokens, False)
        _charge_response_usage(chat, [response])
        self._critic_calls += 1
        # Usage is already recorded even if the judge JSON cannot be parsed.
        decision = json.loads(body)
        multipliers = grounded_evidence_multipliers(
            decision, [c['candidate_id'] for c in candidates], requirements, observation_blocks)
        self._last_critic_decision = decision
        self._event('public_evidence_review', decision=decision, multipliers=multipliers,
                    output_tokens=response.usage.completion_tokens,
                    hidden_verifier_used=False)
        return multipliers

    async def _query_llm(self, chat, prompt, original_instruction='', session=None):
        self._check_budget()
        primary = await self._draw(chat, prompt, 0, self._llm.max_tokens, True)
        candidates = [primary]
        parsed = primary['parsed']
        # Polling a live process and confirming an already reviewed completion
        # are cheap policy transitions; preserve them without another search.
        cheap_transition = (primary['valid'] and (
            (parsed.is_task_complete and self._pending_completion)
            or (not parsed.is_task_complete and parsed.commands
                and all(not c.keystrokes.strip() for c in parsed.commands))))
        for index in range(1, self._pool_size):
            if cheap_transition or not self._optional_time_left():
                break
            credit = self._ledger.remaining()
            # Leave one review-call allowance in the evidence arm. Never use
            # an uncapped proposal to spend budget needed by the live agent.
            reserve = self._critic_max_tokens if self._public_evidence and self._n_episodes > 1 else 0
            limit = min(self._llm.max_tokens, max(0, credit - reserve))
            if limit < 512:
                break
            started = time.monotonic()
            try:
                candidates.append(await self._draw(chat, prompt, index, limit, False))
            except (TimeoutError, httpx.HTTPError) as error:
                self._event('optional_candidate_failed', candidate_id=index,
                            reason=type(error).__name__, returned_token_usage_unknown=True)
                break
            finally:
                self._optional_seconds += time.monotonic() - started
        valid = [c for c in candidates if c['valid']]
        weights = bounded_rank_weights([c['log_likelihood'] for c in valid], self._rank_beta) if valid else []
        evidence = {}
        if self._public_evidence and valid and not cheap_transition and self._optional_time_left():
            task = clipped(original_instruction, 24000)
            # Only user-side messages contain tool observations. Candidate
            # narratives are excluded from this evidence quote corpus.
            observed = clipped('\n\n'.join(m.get('content', '') for m in chat.messages[2:][-12:]
                                           if m.get('role') == 'user') + '\n\n' + prompt, 24000)
            # No tool evidence at the initial action: don't pay for an
            # evidence-only critic that cannot ground its assessments yet.
            if self._n_episodes > 1:
                started = time.monotonic()
                try:
                    evidence = await self._critic(chat, task, observed, valid)
                    weights = [w * evidence.get(c['candidate_id'], 1.)
                               for c, w in zip(valid, weights)]
                except (TimeoutError, httpx.HTTPError, ValueError, TypeError, AttributeError) as error:
                    self._event('public_evidence_review_failed', reason=type(error).__name__)
                finally:
                    self._optional_seconds += time.monotonic() - started
        selected = self._rng.choices(valid, weights=weights, k=1)[0] if valid else primary
        response = selected['response']
        response.extra['public_completion_contradicted'] = (
            selected['parsed'].is_task_complete and evidence.get(selected['candidate_id']) == .25)
        if response.extra['public_completion_contradicted']:
            response.extra['public_completion_issue'] = self._last_critic_decision
        chat.messages.extend([dict(role='user', content=prompt),
                              dict(role='assistant', content=response.content)])
        if chat._interleaved_thinking and response.reasoning_content:
            chat.messages[-1]['reasoning_content'] = response.reasoning_content
        chat.reset_response_chain()
        self._event('action_selected', candidate_id=selected['candidate_id'],
                    candidate_ids=[c['candidate_id'] for c in valid], weights=weights,
                    effective_sample_size=(sum(weights) ** 2 / sum(w*w for w in weights)
                                           if weights else 0),
                    candidate_count=len(candidates), cheap_transition=bool(cheap_transition),
                    **self._ledger.summary())
        return response

    async def _handle_llm_interaction(self, *args, **kwargs):
        commands, complete, feedback, analysis, plan, response = await super()._handle_llm_interaction(
            *args, **kwargs)
        if (response.extra or {}).get('generation_status') != 'complete':
            feedback += ('\nUnfinished reasoning produced no executable action. Choose a different '
                         'approach and use a small command to inspect the actual state. Put long '
                         'constructions into a script; do not enumerate them in reasoning.')
        if (response.extra or {}).get('public_completion_contradicted'):
            complete = False
            feedback += ('\nThe public task review found a requirement contradicted by actual '
                         'terminal output. Recheck the original task and the last observed '
                         'results, then test or fix the unresolved requirement before completion.')
            feedback += '\n' + clipped(json.dumps(
                response.extra['public_completion_issue'], ensure_ascii=False), 4000)
        elif complete and not self._pending_completion:
            feedback += ('\nBefore confirming completion, compare actual outputs with the original '
                         'requirements. Check exact interfaces, direction/conventions, boundary '
                         'cases and performance under the requested conditions. Run a small '
                         'relevant check for claims not yet supported by terminal output.')
        return commands, complete, feedback, analysis, plan, response

    async def _run_agent_loop(self, *args, **kwargs):
        self._ledger = DecodeLedger(self._proposal_multiplier,
                                    proposal_token_limit=self._proposal_limit)
        self._rng = random.Random(self._sampling_seed)
        self._optional_seconds = 0.
        self._critic_calls = 0
        return await super()._run_agent_loop(*args, **kwargs)

    async def run(self, instruction, environment, context):
        try:
            await super().run(instruction, environment, context)
        finally:
            context.metadata = dict(context.metadata or {})
            context.metadata['action_pool_power'] = dict(
                target='finite_pool_bounded_rank_action_policy_tilt',
                exact_sequence_power_target=False, public_evidence=self._public_evidence,
                rank_beta=self._rank_beta, pool_size=self._pool_size,
                hidden_verifier_used_online=False, speculative_tools_executed=0,
                environment_snapshots=0, separate_base_rescore_requests=0,
                critic_calls=getattr(self, '_critic_calls', 0),
                optional_wall_seconds=getattr(self, '_optional_seconds', 0),
                ledger=self._ledger.summary() if hasattr(self, '_ledger') else None,
                budget_scope='returned decode tokens; includes rejected candidates and critic; excludes prefill/tools and unreturned cancelled generation')
