"""Trajectory MCMC followed by bounded task review and ordinary agent repair.

Review feedback is never part of an MH comparison. Repair prompts and usage are
logged separately, and the final result is a hybrid search/repair decision.
"""

import asyncio
import json
import time

import httpx
from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo
from research.agents.public_prefix_branch_smc_20260830 import _clone_chat

from power_agent.artifact_mcmc_power import ArtifactCheckpoint, ArtifactMCMCPower
from power_agent.candidate_identity import candidate_fingerprint, strategy_branch_point
from power_agent.power_review import (
    ReviewResponseError, check_ranking, derive_task_contract, rank_candidates,
    review_candidate, review_evidence, validate_review, verify_contract_requirement,
)


class ReviewedArtifactMCMCPower(ArtifactMCMCPower):
    def __init__(self, *args, review_timeout_sec=150, review_candidate_limit=3,
                 completion_repair_rounds=2, completion_repair_turns=8,
                 completion_repair_budget_sec=1200, **kwargs):
        super().__init__(*args, **kwargs)
        self._review_timeout_sec = float(review_timeout_sec)
        self._review_candidate_limit = int(review_candidate_limit)
        self._completion_repair_rounds = int(completion_repair_rounds)
        self._completion_repair_turns = int(completion_repair_turns)
        self._completion_repair_budget_sec = float(completion_repair_budget_sec)
        if (self._review_timeout_sec <= 0 or self._review_candidate_limit < 1
                or self._completion_repair_rounds < 0 or self._completion_repair_turns < 1
                or self._completion_repair_budget_sec <= 0):
            raise ValueError('Invalid review/repair configuration')
        self._review_sessions = {}
        self._review_feedback = {}
        self._review_calls = 0
        self._post_search_review = False
        self._selection_audit = None
        self._task_contract = None

    def version(self):
        return '2026.09.15.3'

    async def run(self, instruction, environment, context):
        try:
            await super().run(instruction, environment, context)
        finally:
            details = (context.metadata or {}).get('cumulative_mcmc_power', {})
            details.update(final_output_method='trajectory_mcmc_then_task_review_and_repair',
                           completion_review=getattr(self, '_last_review', None),
                           review_calls=self._review_calls,
                           repair_rounds=getattr(self, '_repair_rounds_used', 0),
                           review_wall_seconds=getattr(self, '_review_wall_seconds', 0))

    async def _open_session(self, branches, index, cwd):
        session = await super()._open_session(branches, index, cwd)
        self._review_sessions[index] = session
        return session

    async def _search_saved(self, branches, root_chat, root_prompt, hostname, session, responses):
        self._search_root_prompt = root_prompt
        self._event('review_configuration', candidate_limit=self._review_candidate_limit,
                    repair_rounds=self._completion_repair_rounds,
                    repair_turns=self._completion_repair_turns,
                    repair_budget_sec=self._completion_repair_budget_sec,
                    review_timeout_sec=self._review_timeout_sec,
                    feedback_used_in_mh=False)
        return await super()._search_saved(branches, root_chat, root_prompt, hostname, session, responses)

    def _context_for_state(self, root_chat, root_prompt, turns):
        if not self._post_search_review:
            return super()._context_for_state(root_chat, root_prompt, turns)
        chat = _clone_chat(root_chat)
        prompt, pending = root_prompt, False
        for turn in turns:
            # Repair inputs include external review feedback; preserve it verbatim
            # when rebuilding context after invalid-generation retries or a round.
            self._commit_planned_response(chat, turn.input_prompt, turn.response)
            prompt, pending = turn.observation, turn.pending_completion_after
        feedback = self._review_feedback.get(tuple(t.sample_id for t in turns))
        if feedback:
            prompt += '\n\n' + feedback
            pending = False
        return chat, prompt, pending

    async def _handle_llm_interaction(self, chat, prompt, original_instruction='', session=None):
        if not self._publishing or not self._repair_rounds_used:
            return await super()._handle_llm_interaction(chat, prompt, original_instruction, session)
        turn = self._selected_state.turns[self._publish_index]
        self._publish_index += 1
        self._turn_count = self._publish_index
        self._published_turn = turn
        self._commit_planned_response(chat, turn.input_prompt, turn.response)
        # An earlier completion declaration was reopened by external review.
        # Publish the recorded repair prompts and continue to the actual last turn.
        complete = turn.complete and not (turn.terminal and self._publish_index < len(self._selected_state.turns))
        return turn.commands, complete, turn.feedback, turn.analysis, turn.plan, turn.response

    def _review_options(self):
        incumbent = dict(candidate_id='incumbent', turns=list(self._retained.turns),
                         checkpoints=list(self._retained_checkpoints), index=self._retained_index)
        options = [incumbent]
        ids = tuple(t.sample_id for t in incumbent['turns'])
        # Prefer alternatives that changed actions over additional completion text.
        def signature(item):
            return candidate_fingerprint(item['turns'])
        seen = {signature(incumbent)}
        archived = [c for c in self._completed_candidates if tuple(c['sample_ids']) != ids]
        for candidate in reversed(archived):
            key = signature(candidate)
            if key not in seen:
                options.append(candidate)
                seen.add(key)
            if len(options) >= self._review_candidate_limit:
                break
        for candidate in reversed(archived):
            if len(options) >= self._review_candidate_limit:
                break
            if not any(o['candidate_id'] == candidate['candidate_id'] for o in options):
                options.append(candidate)
        return options[:self._review_candidate_limit]

    @staticmethod
    def _charge_review(model, result, usage, responses):
        responses.append(LLMResponse(content=json.dumps(result), model_name=model.model_name,
            usage=UsageInfo(prompt_tokens=usage.get('prompt_tokens', 0),
                            completion_tokens=usage.get('completion_tokens', 0),
                            cache_tokens=0, cost_usd=0.0)))

    async def _review_call(self, function, model, *args, responses):
        remaining = self._sampling_deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Review/repair budget exhausted')
        self._review_calls += 1
        timeout = min(self._review_timeout_sec, remaining)
        started = time.monotonic()
        try:
            async with asyncio.timeout(timeout):
                result, usage = await function(model, *args,
                    seed=self._seed(self._stage, 2000 + self._review_calls), timeout=timeout)
        except ReviewResponseError as error:
            self._charge_review(model, {'error': str(error)}, error.usage, responses)
            self._event('review_model_call', call=self._review_calls, kind=function.__name__,
                        usage=error.usage, error=str(error), wall_seconds=time.monotonic() - started)
            raise
        self._charge_review(model, result, usage, responses)
        self._event('review_model_call', call=self._review_calls, kind=function.__name__,
                    usage=usage, wall_seconds=time.monotonic() - started)
        return result

    async def _assess(self, option, model, task, responses):
        evidence = review_evidence(option['candidate_id'], option['turns'])
        self._event('candidate_review_input', candidate_id=option['candidate_id'],
                    evidence=evidence, task=task)
        try:
            review = await self._review_call(
                review_candidate, model, task, evidence, getattr(self, '_task_contract', None),
                responses=responses)
            review = validate_review(
                review, task, evidence, getattr(self, '_task_contract', None))
        except (ValueError, KeyError, TypeError, httpx.HTTPError, TimeoutError) as error:
            review = dict(status='uncertain', findings=[], numeric_checks=[],
                          reason='Independent review unavailable; inspect original requirements.',
                          error_type=type(error).__name__)
            self._event('candidate_review_failed', candidate_id=option['candidate_id'],
                        reason=type(error).__name__, message=str(error))
        self._event('candidate_review', candidate_id=option['candidate_id'], **review)
        return review

    async def _choose(self, options, reviews, model, task, responses):
        self._selection_audit = None
        if len(options) == 1:
            return options[0], 'Only candidate; independently reviewed.'
        try:
            decision = await self._review_call(rank_candidates, model, task, reviews, responses=responses)
            ids = [o['candidate_id'] for o in options]
            ranking = decision.get('ranking', [])
            if len(ranking) != len(ids) or set(ranking) != set(ids):
                raise ValueError('Ranking must contain every supplied candidate exactly once')
            # A fresh audit sees raw actions, not only the earlier reviewers'
            # summaries, so it can catch shared semantic misconceptions.
            evidence = {
                option['candidate_id']: {
                    key: value for key, value in review_evidence(
                        option['candidate_id'], option['turns']).items()
                    if key != 'action_ledger'
                }
                for option in options
            }
            confirmation = await self._review_call(
                check_ranking, model, task, getattr(self, '_task_contract', None), evidence,
                reviews, decision, responses=responses)
            self._event('candidate_ranking', decision=decision, confirmation=confirmation)
            if 'recommended_candidate' not in confirmation:
                if confirmation.get('consistent') is not True:
                    raise ValueError('Independent audit rejected the candidate ranking')
                recommended = ranking[0]
                status, confidence, findings = reviews[recommended]['status'], 'low', []
            else:
                recommended = confirmation.get('recommended_candidate')
                status = confirmation.get('recommended_status')
                confidence = confirmation.get('confidence')
                findings = confirmation.get('findings')
                checks = confirmation.get('contract_checks')
                if (recommended not in ids or status not in {'complete', 'needs_work', 'uncertain'}
                        or confidence not in {'high', 'medium', 'low'} or not isinstance(findings, list)
                        or not isinstance(checks, list)):
                    raise ValueError('Independent audit returned an invalid decision')
                normalized_task = ' '.join(task.replace('`', '').split())
                for finding in findings:
                    quote = ' '.join(str(finding.get('requirement_quote', '')).replace('`', '').split())
                    finding['requirement_quote_verified'] = bool(quote and quote in normalized_task)
                if status == 'needs_work' and not any(
                        item['requirement_quote_verified'] for item in findings):
                    status = 'uncertain'
                contract_requirements = (getattr(self, '_task_contract', None) or {}).get(
                    'requirements', [])
                expected_quotes = [
                    ' '.join(str(item.get('requirement_quote', '')).replace('`', '').split())
                    for item in contract_requirements
                ]
                checked_quotes = [
                    ' '.join(str(item.get('requirement_quote', '')).replace('`', '').split())
                    for item in checks
                ]
                if (len(checks) != len(contract_requirements)
                        or sorted(checked_quotes) != sorted(expected_quotes)
                        or any(item.get('candidate_id') != recommended for item in checks)):
                    raise ValueError('Independent audit did not cover every task contract')
                if any(item.get('passes') is False for item in checks):
                    status = 'needs_work'
                elif any(item.get('passes') is not True for item in checks):
                    status = 'uncertain'
                for requirement_index, requirement in enumerate(contract_requirements):
                    if (requirement.get('verification_kind') not in {
                            'semantic_mapping', 'state_dependency', 'derived_output', 'api_contract'}
                            and requirement.get('evidence_policy') not in {
                                'independent_derivation', 'api_fidelity'}):
                        continue
                    check = await self._review_call(
                        verify_contract_requirement, model, requirement,
                        evidence[recommended], responses=responses)
                    literal_objects = check.get('literal_objects')
                    derived_objects = check.get('derived_objects')
                    if (not isinstance(literal_objects, list)
                            or not isinstance(derived_objects, list)
                            or check.get('passes') not in {True, False, None}):
                        raise ValueError('Focused contract check returned an invalid decision')
                    evidence_text = ' '.join(json.dumps(
                        evidence[recommended], ensure_ascii=False).replace('`', '').split())
                    grounded = bool(literal_objects) and all(
                        ' '.join(str(item).replace('`', '').split()) in evidence_text
                        for item in literal_objects)
                    if not grounded:
                        check['passes'] = None
                    self._event('contract_requirement_checked', candidate_id=recommended,
                                requirement_index=requirement_index,
                                requirement=requirement, grounded=grounded, **check)
                    if check['passes'] is False:
                        status = 'needs_work'
                        findings.append(dict(
                            requirement_quote=requirement['requirement_quote'],
                            evidence=check.get('violation') or check.get('reason', ''),
                            next_action='Inspect and repair this semantic mismatch, then verify it.',
                            requirement_quote_verified=True))
                    elif check['passes'] is not True and status == 'complete':
                        status = 'uncertain'
            if confidence != 'high' and recommended != 'incumbent':
                recommended = 'incumbent'
                status = reviews['incumbent']['status']
                findings = []
            selected = next(o for o in options if o['candidate_id'] == recommended)
            self._selection_audit = dict(confirmation, recommended_candidate=recommended,
                                         recommended_status=status, findings=findings)
            return selected, confirmation.get('reason', decision.get('reason', ''))
        except (AttributeError, ValueError, KeyError, TypeError, httpx.HTTPError, TimeoutError) as error:
            self._event('candidate_ranking_failed', reason=type(error).__name__, message=str(error),
                        kept=options[0]['candidate_id'])
            self._selection_audit = dict(
                recommended_candidate=options[0]['candidate_id'],
                recommended_status='uncertain', findings=[],
                reason='Independent raw-evidence audit was unavailable or incomplete.')
            return options[0], 'Kept incumbent because ranking could not be confirmed.'

    def _merge_selection_audit(self, review, selected):
        audit = getattr(self, '_selection_audit', None)
        if not audit or audit.get('recommended_candidate') != selected['candidate_id']:
            return review
        status_order = {'complete': 0, 'uncertain': 1, 'needs_work': 2}
        merged = dict(review)
        merged['status'] = max(
            (review['status'], audit['recommended_status']), key=status_order.get)
        verified = [item for item in audit.get('findings', [])
                    if item.get('requirement_quote_verified')]
        merged['findings'] = list(review.get('findings', [])) + verified
        merged['selection_audit'] = audit
        return merged

    async def _activate(self, option, branches, hostname):
        ids = [t.sample_id for t in option['turns']]
        if ids == [t.sample_id for t in self._retained.turns]:
            return
        checkpoint = option['checkpoints'][-1]
        if checkpoint.image is None:
            # A live result is never reconstructed from a files-only checkpoint.
            index = option['index']
        else:
            index = 1 - self._retained_index
            await self._fork_checkpoint(branches, index, checkpoint, hostname)
        self._retain(option['turns'], option['checkpoints'], index)

    async def _repair(self, task, review, branches, hostname, root_chat, responses, round_index,
                      diversify=False):
        turns = list(self._retained.turns)
        checkpoints = list(self._retained_checkpoints)
        index = self._retained_index
        branch_point = len(turns)
        if diversify and checkpoints[-1].image is not None:
            branch_point = strategy_branch_point(turns, checkpoints)
            turns, checkpoints = turns[:branch_point], checkpoints[:branch_point + 1]
            index = 1 - index
            session = await self._fork_checkpoint(
                branches, index, checkpoints[-1], hostname)
            self._retain(turns, checkpoints, index)
            self._event('alternative_strategy_started', round=round_index,
                        cut_point=branch_point, checkpoint=checkpoints[-1].image,
                        retained_prefix_sample_ids=[turn.sample_id for turn in turns])
        elif checkpoints[-1].image is not None:
            index = 1 - index
            session = await self._fork_checkpoint(branches, index, checkpoints[-1], hostname)
            self._retain(turns, checkpoints, index)
        else:
            session = self._review_sessions[index]
        feedback = ('Independent review after trajectory search. Treat this as fallible feedback; '
                    'inspect the actual files and output before changing them. Preserve working '
                    'parts. Check or repair the listed issue, then verify against the original '
                    'requirements. A requirement_quote_verified=false or grounded=false entry '
                    'is an unverified concern: consult the original task before treating it as '
                    'a requirement. Do not weaken requirements or rely on a printed PASS.\n'
                    'ORIGINAL TASK:\n' + task + '\nREVIEW:\n' + json.dumps(review, ensure_ascii=False))
        if diversify:
            feedback += ('\nALTERNATIVE-STRATEGY REQUIREMENT:\nThe prior implementation remained '
                         'unresolved after review and repair. Start from this earlier artifact state. '
                         'Formulate and implement a materially different solution strategy; do not '
                         'recreate the prior implementation with cosmetic edits. Reuse valid setup '
                         'work, then obtain direct evidence for the original requirements.')
        self._review_feedback[tuple(t.sample_id for t in turns)] = feedback
        self._event('completion_repair_started', round=round_index, feedback=feedback,
                    selected_sample_ids=[t.sample_id for t in turns], mh_enabled=False,
                    mode='alternative_strategy' if diversify else 'local_repair',
                    branch_point=branch_point)
        try:
            await self._extend_saved(turns, checkpoints, len(turns) + self._completion_repair_turns,
                index, session, root_chat, self._search_root_prompt,
                self._seed(self._stage, 3000 + round_index), responses, True)
        except (RuntimeError, TimeoutError) as error:
            if self._incumbent_dirty:
                turn = self._pending_action_turn
                self._record_interrupted_turn(turn, session, error, '')
                self._retain(self._retained.turns + [turn], self._retained_checkpoints + [
                    ArtifactCheckpoint(None, self._retained_checkpoints[-1].cwd, turn.sample_id)], index)
            self._event('completion_repair_interrupted', reason=type(error).__name__, message=str(error),
                        selected_sample_ids=[t.sample_id for t in self._retained.turns])
        prefix = 'alternative' if diversify else 'repaired'
        return dict(candidate_id=f'{prefix}-{round_index}', turns=list(self._retained.turns),
                    checkpoints=list(self._retained_checkpoints), index=self._retained_index)

    async def _select_completed(self, root_chat, task, branches, hostname, responses):
        if not self._retained.turns:
            return
        started = time.monotonic()
        self._post_search_review = True
        self._repair_rounds_used = 0
        # The reserved review window is part of the original sampling budget.
        total_deadline = self._sampling_deadline + self._sampling_boundary_reserve_sec - 120
        self._sampling_deadline = min(total_deadline, started + self._completion_repair_budget_sec)
        options = self._review_options()
        model = root_chat._model
        try:
            self._task_contract = await self._review_call(
                derive_task_contract, model, task, responses=responses)
            requirements = self._task_contract.get('requirements')
            if (not isinstance(requirements, list) or not requirements
                    or any(item.get('verification_kind') not in {
                        'semantic_mapping', 'state_dependency', 'numeric', 'existence',
                        'derived_output', 'api_contract'}
                        for item in requirements)):
                raise ValueError('Task contract has no requirements list')
            defaults = {
                'semantic_mapping': 'direct_observation',
                'state_dependency': 'direct_observation',
                'numeric': 'direct_observation',
                'existence': 'direct_observation',
                'derived_output': 'independent_derivation',
                'api_contract': 'api_fidelity',
            }
            allowed_policies = {
                'direct_observation', 'repeated_measurement',
                'independent_derivation', 'api_fidelity',
            }
            for requirement in requirements:
                if requirement.get('evidence_policy') not in allowed_policies:
                    requirement['evidence_policy'] = defaults[requirement['verification_kind']]
            self._event('task_contract_derived', contract=self._task_contract)
        except (AttributeError, ValueError, KeyError, TypeError, httpx.HTTPError, TimeoutError) as error:
            self._task_contract = {}
            self._event('task_contract_failed', reason=type(error).__name__, message=str(error))
        reviews = {}
        for option in options:
            reviews[option['candidate_id']] = await self._assess(option, model, task, responses)
        selected, reason = await self._choose(options, reviews, model, task, responses)
        await self._activate(selected, branches, hostname)
        review = self._merge_selection_audit(reviews[selected['candidate_id']], selected)
        consecutive_needs_work = 1 if review['status'] == 'needs_work' else 0
        for round_index in range(1, self._completion_repair_rounds + 1):
            if review['status'] == 'complete' or time.monotonic() + 30 >= self._sampling_deadline:
                break
            # Keep the previous state as a selectable fallback after repair.
            previous = dict(selected, turns=list(self._retained.turns),
                            checkpoints=list(self._retained_checkpoints), index=self._retained_index)
            diversify = consecutive_needs_work >= 2
            repaired = await self._repair(
                task, review, branches, hostname, root_chat, responses, round_index,
                diversify=diversify)
            self._repair_rounds_used = round_index
            repaired_review = await self._assess(repaired, model, task, responses)
            if previous['checkpoints'][-1].image is None:
                selected, reason = repaired, 'Continued the existing live process state.'
            else:
                selected, reason = await self._choose([previous, repaired],
                    {previous['candidate_id']: review, repaired['candidate_id']: repaired_review},
                    model, task, responses)
            await self._activate(selected, branches, hostname)
            chosen_review = (repaired_review
                             if selected['candidate_id'] == repaired['candidate_id'] else review)
            review = self._merge_selection_audit(chosen_review, selected)
            consecutive_needs_work = (
                consecutive_needs_work + 1 if review['status'] == 'needs_work' else 0)
        self._last_review = review
        self._final_selection = dict(selected_candidate=selected['candidate_id'], reason=reason,
                                     review_status=review['status'])
        self._review_wall_seconds = time.monotonic() - started
        self._event('final_candidate_selected', **self._final_selection,
                    candidates=[o['candidate_id'] for o in options],
                    selected_sample_ids=[t.sample_id for t in self._retained.turns],
                    repair_rounds=self._repair_rounds_used, wall_seconds=self._review_wall_seconds,
                    method='post_search_review_and_repair')
