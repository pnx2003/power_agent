"""Controlled search/review cells on the same trajectory agent scaffold."""

import asyncio
import math
import time
from collections import OrderedDict
from dataclasses import dataclass

from power_agent.artifact_mcmc_power import ArtifactCheckpoint, ArtifactMCMCPower
from power_agent.cumulative_mcmc_power import RecordedActionTurn
from power_agent.incremental_mcmc_power_smc import IncompleteGenerationError
from power_agent.reviewed_artifact_mcmc_power import ReviewedArtifactMCMCPower
from power_agent.power_mh_kernel import (
    cut_probability, global_cut_probability, log_mh_ratio, repetitive_token_tail,
    boundary_mixture_probability,
)
from power_agent.sampling_cost import DecodeLedger
from pnx.agentbay_env import AgentBayTransportError


@dataclass
class PartialPolicyTurn:
    """An assistant response cut before its action is executable."""

    input_prompt: str
    token_ids: list[int]
    base_logprobs: list[float]
    proposal_logprobs: list[float]
    seed: int
    target_logprobs: list[float] | None = None


@dataclass
class ExactPolicyState:
    turns: list[RecordedActionTurn]
    checkpoints: list[ArtifactCheckpoint]
    partial: PartialPolicyTurn | None = None


@dataclass(frozen=True)
class CachedToolTransition:
    checkpoint: ArtifactCheckpoint
    terminal_output: str


class FactorialArtifactMCMCPower(ReviewedArtifactMCMCPower):
    ARM = 'mcmc_review'
    SEARCH_ENABLED = True
    REVIEW_ENABLED = True

    def __init__(self, *args, **kwargs):
        # Completion archiving belongs to the review/selection factor.
        kwargs['final_candidate_selection'] = self.REVIEW_ENABLED
        super().__init__(*args, **kwargs)
        self._configured_mcmc_steps = self._mcmc_steps
        if not self.SEARCH_ENABLED:
            self._mcmc_steps = 0
        self._repair_rounds_used = 0

    @classmethod
    def name(cls):
        return 'v29-' + cls.ARM

    def version(self):
        return '2026.09.15.3'

    def _sampling_target(self):
        if not self.SEARCH_ENABLED:
            return 'base_agent_policy_without_suffix_search'
        return super()._sampling_target()

    async def run(self, instruction, environment, context):
        try:
            await super().run(instruction, environment, context)
        finally:
            details = (context.metadata or {}).get('cumulative_mcmc_power', {})
            details.update(experiment_arm=self.ARM, search_enabled=self.SEARCH_ENABLED,
                           review_enabled=self.REVIEW_ENABLED, sampling_seed=self._sampling_seed,
                           configured_mcmc_steps=self._configured_mcmc_steps,
                           final_output_method=self.ARM,
                           publication_mode='recorded_turns_only')

    async def _search_saved(self, branches, root_chat, root_prompt, hostname, session, responses):
        self._event('factorial_configuration', arm=self.ARM,
                    search_enabled=self.SEARCH_ENABLED, review_enabled=self.REVIEW_ENABLED,
                    sampling_seed=self._sampling_seed, effective_mcmc_steps=self._mcmc_steps,
                    sampling_budget_sec=self._sampling_budget_sec,
                    reserve_sec=self._sampling_boundary_reserve_sec)
        if not self.REVIEW_ENABLED:
            return await ArtifactMCMCPower._search_saved(
                self, branches, root_chat, root_prompt, hostname, session, responses)
        return await super()._search_saved(branches, root_chat, root_prompt, hostname, session, responses)

    async def _select_completed(self, root_chat, task, branches, hostname, responses):
        if self.REVIEW_ENABLED:
            return await super()._select_completed(root_chat, task, branches, hostname, responses)
        self._last_review = None
        self._repair_rounds_used = 0
        self._final_selection = dict(selected_candidate='incumbent',
                                     reason='Review and candidate selection disabled for this cell.')
        self._event('final_candidate_selected', **self._final_selection,
                    selected_sample_ids=[t.sample_id for t in self._retained.turns],
                    repair_rounds=0, method='retained_state_without_review')


class SingleTrajectory(FactorialArtifactMCMCPower):
    ARM = 'single'
    SEARCH_ENABLED = False
    REVIEW_ENABLED = False


class SingleTrajectoryReview(FactorialArtifactMCMCPower):
    ARM = 'single_review'
    SEARCH_ENABLED = False


class TrajectoryMCMC(FactorialArtifactMCMCPower):
    ARM = 'mcmc'
    REVIEW_ENABLED = False


class TrajectoryMCMCReview(FactorialArtifactMCMCPower):
    pass


class TrajectoryMCMCAdjudicated(TrajectoryMCMCReview):
    """MCMC plus raw-evidence adjudication used by the v30 validation."""

    ARM = 'mcmc_adjudicated'

    @classmethod
    def name(cls):
        return 'v30-mcmc-adjudicated'


class TrajectoryMCMCEvidenceAdjudicated(TrajectoryMCMCAdjudicated):
    """Deduplicated search plus contract-grounded alternative-strategy repair."""

    ARM = 'mcmc_evidence_adjudicated'

    @classmethod
    def name(cls):
        return 'v31-mcmc-evidence-adjudicated'


class ExactTrajectoryPowerMCMC(TrajectoryMCMC):
    """Paper power target restricted to executable Agent-turn boundaries.

    The paper samples fixed token sequences and may cut at every token. An
    interactive trajectory can only be restored before an executed action, so
    this kernel samples ``p(actions) ** alpha`` on that smaller state space. It
    deliberately rejects the turn-mean and repetition tilts used by earlier
    experiments because those define different target distributions.
    """

    ARM = 'exact_trajectory_power'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        expected_temperature = 1.0 / self._fixed_alpha
        invalid = []
        if self._token_block_mode:
            invalid.append('token_block_mode must be false')
        if self._trajectory_score_mode != 'token_sum':
            invalid.append('trajectory_score_mode must be token_sum')
        if self._length_normalize_scores:
            invalid.append('length_normalize_scores must be false')
        if self._repetition_penalty != 0:
            invalid.append('repetition_penalty must be zero')
        if self._recent_cut_probability != 0:
            invalid.append('recent_cut_probability must be zero')
        if not math.isclose(self._proposal_temperature, expected_temperature,
                            rel_tol=0, abs_tol=1e-12):
            invalid.append('proposal_temperature must equal 1 / fixed_alpha')
        if invalid:
            raise ValueError('Exact trajectory power kernel: ' + '; '.join(invalid))

    @classmethod
    def name(cls):
        return 'exact-trajectory-power-mcmc'

    def version(self):
        return '2026.09.16.1'

    def _sampling_target(self):
        return ('paper_sequence_power_target_on_agent_actions_'
                'with_uniform_restorable_turn_boundaries')

    async def run(self, instruction, environment, context):
        try:
            await super().run(instruction, environment, context)
        finally:
            details = (context.metadata or {}).get('cumulative_mcmc_power', {})
            details.update(
                paper_target_preserved=True,
                paper_proposal_temperature_preserved=True,
                paper_uniform_cut_preserved_on_available_boundaries=True,
                paper_token_cut_space_preserved=False,
                adaptation_boundary='restorable_agent_turn',
                environment_assumption='deterministic_given_checkpoint_and_actions',
            )


class ExactTokenTrajectoryPowerMCMC(TrajectoryMCMC):
    """Sequence-power MH with exact policy-token cuts across Agent turns."""

    ARM = 'exact_token_trajectory_power'

    def __init__(self, *args, **kwargs):
        self._exact_cut_window = int(kwargs.pop('exact_cut_window', 0))
        self._exact_global_cut_probability = float(kwargs.pop('exact_global_cut_probability', 1.0))
        self._exact_scale_global_by_length = bool(kwargs.pop('exact_scale_global_by_length', False))
        self._require_inverse_temperature = bool(kwargs.pop('require_inverse_temperature', True))
        self._decode_ledger = DecodeLedger(
            kwargs.pop('proposal_token_multiplier', None),
            proposal_token_limit=kwargs.pop('proposal_token_limit', None))
        self._exact_boundary_cut_probability = float(kwargs.pop('exact_boundary_cut_probability', 0))
        self._exact_stop_search_on_terminal = bool(kwargs.pop('exact_stop_search_on_terminal', False))
        self._exact_continue_after_proposal_timeout = bool(kwargs.pop('exact_continue_after_proposal_timeout', False))
        self._exact_repetition_tail_tokens = int(kwargs.pop('exact_repetition_tail_tokens', 0))
        self._exact_reject_capped_proposals = bool(kwargs.pop('exact_reject_capped_proposals', False))
        self._search_disabled_reason = None
        if not 0 <= self._exact_boundary_cut_probability <= 1:
            raise ValueError('boundary cut probability must be in [0, 1]')
        if self._exact_cut_window < 0 or not 0 < self._exact_global_cut_probability <= 1:
            raise ValueError('cut window must be nonnegative and global cut probability in (0, 1]')
        self._propagate_sampling_errors = True
        self._checkpoint_min_free_gib = float(kwargs.pop('checkpoint_min_free_gib', 20.0))
        self._transition_cache_size = int(kwargs.pop('transition_cache_size', 8))
        if self._transition_cache_size < 0:
            raise ValueError('transition_cache_size must be nonnegative')
        self._transition_cache = OrderedDict()
        if not math.isfinite(self._checkpoint_min_free_gib) or self._checkpoint_min_free_gib < 0:
            raise ValueError('checkpoint_min_free_gib must be finite and nonnegative')
        # Preserve the current live container while proposals fork from older
        # restorable prefixes. Never clone process state via a filesystem image.
        kwargs['require_restorable_turns'] = False
        # Long-running commands have no process-memory checkpoint.  Honor the
        # caller's busy policy so those commands can finish on the live branch
        # before the sampler resumes proposals from a quiescent checkpoint.
        kwargs.setdefault('defer_mcmc_while_busy', True)
        # The paper sampler returns the retained Markov-chain state.  A
        # post-hoc LLM reranker changes that decision rule and can overwrite a
        # valid incumbent, so exact mode must not archive/rerank terminal draws.
        kwargs['final_candidate_selection'] = False
        super().__init__(*args, **kwargs)
        self._final_candidate_selection = False
        self._proposal_failure_policy_name = (
            'invalid_generation_is_self_transition_infrastructure_error_aborts'
        )
        self._max_proposal_failures_per_stage = self._mcmc_steps
        self._mcmc_step_accounting = 'proposal_draws_including_invalid_self_transitions'
        if self._decode_ledger.proposal_multiplier is not None:
            self._mcmc_step_accounting = 'auxiliary_cut_draws_including_decode_budget_skips'
        # Redrawing an incumbent after hitting its cap is not an MH update.
        self._incumbent_generation_attempts = 1
        expected_temperature = 1.0 / self._fixed_alpha
        invalid = []
        if not self._token_block_mode:
            invalid.append('token_block_mode must be true')
        if self._trajectory_score_mode != 'token_sum':
            invalid.append('trajectory_score_mode must be token_sum')
        if self._length_normalize_scores:
            invalid.append('length_normalize_scores must be false')
        if self._repetition_penalty != 0:
            invalid.append('repetition_penalty must be zero')
        if self._recent_cut_probability != 0:
            invalid.append('recent_cut_probability must be zero')
        if self._cut_distribution_mode != 'exact_policy_token':
            invalid.append('cut_distribution_mode must be exact_policy_token')
        if self._require_inverse_temperature and not math.isclose(self._proposal_temperature, expected_temperature,
                            rel_tol=0, abs_tol=1e-12):
            invalid.append('proposal_temperature must equal 1 / fixed_alpha')
        if not math.isclose(self._incumbent_temperature, self._proposal_temperature,
                            rel_tol=0, abs_tol=1e-12):
            invalid.append('incumbent_temperature must equal proposal_temperature')
        if invalid:
            raise ValueError('Exact token-trajectory power kernel: ' + '; '.join(invalid))

    @classmethod
    def name(cls):
        return 'exact-token-trajectory-power-mcmc'

    def version(self):
        return '2026.09.30.1'

    def _transition_cache_key(self, checkpoint, turn, pending):
        if (not checkpoint.image or not turn.commands or not self._transition_cache_size
                or (turn.feedback and 'ERROR:' in turn.feedback)):
            return None
        return (checkpoint.image, checkpoint.cwd, checkpoint.tmux_prefix_pending,
                pending, tuple((command.keystrokes, command.duration_sec)
                               for command in turn.commands))

    def _remember_tool_transition(self, key, turn, checkpoint):
        if (key is None or checkpoint.image is None or turn.timeout_occurred
                or getattr(self, '_turn_work', None)):
            return
        self._transition_cache[key] = CachedToolTransition(
            checkpoint, turn.terminal_output)
        self._transition_cache.move_to_end(key)
        self._event('tool_transition_cache_stored', sample_id=turn.sample_id,
                    post_action_image=checkpoint.image)
        while len(self._transition_cache) > self._transition_cache_size:
            _, evicted = self._transition_cache.popitem(last=False)
            self._event('tool_transition_cache_evicted',
                        source_sample_id=evicted.checkpoint.sample_id)

    async def _collect_checkpoints(self, checkpoints):
        cache = getattr(self, '_transition_cache', None)
        if cache is not None and not getattr(self, '_live_images', None):
            cache.clear()
        cached = [entry.checkpoint for entry in cache.values()] if cache else []
        await super()._collect_checkpoints([*checkpoints, *cached])

    def _sampling_target(self):
        if getattr(self, '_exact_cut_window', 0):
            return ('agent_policy_power_target_with_corrected_local_global_token_cuts_'
                    'conditional_on_restore_assumptions')
        return ('paper_sequence_power_target_on_agent_policy_tokens_'
                'with_uniform_restorable_policy_token_cuts')

    async def _vm_free_kib(self):
        output = await self._command("df -Pk / | awk 'NR==2 {print $4}'", timeout=30)
        return int(output)

    async def _save_checkpoint(self, branches, index, session, sample_id):
        # Once search is permanently unavailable, the live incumbent never
        # forks again. Keep its process state without committing unused images.
        # A proposal still needs a snapshot for reverse-cut support, even when
        # its last generation has just exhausted the absolute proposal cap.
        reason = self._inactive_search_checkpoint_reason(session)
        if reason:
            cwd = await self._cwd(session.environment)
            self._event('checkpoint_skipped', sample_id=sample_id, branch_index=index,
                        reason=reason, live_process_state_preserved=True)
            return ArtifactCheckpoint(None, cwd, sample_id)
        minimum_kib = int(self._checkpoint_min_free_gib * 1024 * 1024)
        if minimum_kib:
            free_kib = await self._vm_free_kib()
            if free_kib < minimum_kib:
                for command in ('sudo docker image prune -f', 'sudo apt-get clean'):
                    try:
                        await self._command(command, timeout=120)
                    except RuntimeError as error:
                        self._event('vm_storage_cleanup_warning', command=command,
                                    message=str(error)[-500:])
                free_kib = await self._vm_free_kib()
                if free_kib < minimum_kib:
                    cwd = await self._cwd(session.environment)
                    self._event('checkpoint_deferred', sample_id=sample_id,
                                branch_index=index, reason='vm_disk_pressure',
                                free_gib=round(free_kib / (1024 * 1024), 2),
                                min_free_gib=self._checkpoint_min_free_gib)
                    return ArtifactCheckpoint(None, cwd, sample_id)
        return await super()._save_checkpoint(branches, index, session, sample_id)

    def _inactive_search_checkpoint_reason(self, session):
        if (session is not getattr(self, '_incumbent_session', None)
                or getattr(self, '_incumbent_phase', None) != 'checkpoint'
                or not getattr(self, '_preserve_live_on_action_error', False)
                or getattr(self, '_final_candidate_selection', False)):
            return None
        if getattr(self, '_search_disabled_reason', None):
            return self._search_disabled_reason
        retained = getattr(self, '_retained', None)
        if (getattr(self, '_exact_stop_search_on_terminal', False)
                and retained is not None and retained.turns and retained.turns[-1].terminal):
            return 'terminal_incumbent_preserved'
        ledger = getattr(self, '_decode_ledger', None)
        # Multiplier credit can replenish on the next incumbent extension;
        # only the absolute cap makes token exhaustion permanent.
        if (ledger is not None and ledger.proposal_token_limit is not None
                and ledger.proposal_tokens >= ledger.proposal_token_limit):
            return 'absolute_proposal_token_budget_exhausted'
        budget = self._proposal_budget_sec()
        if budget is not None and self._proposal_spent_sec >= budget:
            return 'proposal_wall_budget_exhausted'
        return None

    async def _select_completed(self, root_chat, task, branches, hostname, responses):
        self._event(
            'post_mh_selection_disabled',
            selected_candidate='incumbent',
            reason='paper_exact_returns_retained_mh_state',
        )

    def _draw_exact_cut(self, cuts, total_tokens):
        window = getattr(self, '_exact_cut_window', 0)
        global_probability = getattr(self, '_exact_global_cut_probability', 1.0)
        scale_by_length = getattr(self, '_exact_scale_global_by_length', False)
        effective_global = global_cut_probability(
            total_tokens, window, global_probability, scale_by_length)
        eligible = cuts
        if window and self._rng.random() >= effective_global:
            eligible = [i for i in cuts if i >= total_tokens - window] or cuts
        cut = eligible[self._rng.randrange(len(eligible))]
        return cut, cut_probability(cut, cuts, total_tokens, window, global_probability,
                                    scale_by_length)

    @classmethod
    def _recent_action_boundaries(cls, state):
        cursor = 0
        boundaries = []
        total = cls._exact_token_count(state)
        for i, turn in enumerate(state.turns):
            if cursor < total and state.checkpoints[i].image is not None:
                boundaries.append(cursor)
            cursor += len(turn.response.completion_token_ids or [])
        if state.partial is not None and cursor < total and state.checkpoints[-1].image is not None:
            boundaries.append(cursor)
        return boundaries[-2:]

    def _state_cut_probability(self, state, cut, cuts):
        base = cut_probability(cut, cuts, self._exact_token_count(state),
                               getattr(self, '_exact_cut_window', 0),
                               getattr(self, '_exact_global_cut_probability', 1),
                               getattr(self, '_exact_scale_global_by_length', False))
        return boundary_mixture_probability(cut, base, self._recent_action_boundaries(state),
                                            getattr(self, '_exact_boundary_cut_probability', 0))

    def _draw_state_cut(self, state, cuts):
        probability = getattr(self, '_exact_boundary_cut_probability', 0)
        if probability == 0:
            return self._draw_exact_cut(cuts, self._exact_token_count(state))
        boundaries = self._recent_action_boundaries(state)
        if boundaries and self._rng.random() < probability:
            cut = boundaries[self._rng.randrange(len(boundaries))]
        else:
            cut, _ = self._draw_exact_cut(cuts, self._exact_token_count(state))
        return cut, self._state_cut_probability(state, cut, cuts)

    @staticmethod
    def _exact_token_count(state):
        count = sum(len(turn.response.completion_token_ids or [])
                    for turn in state.turns)
        if state.partial is not None:
            count += len(state.partial.token_ids)
        return count

    @staticmethod
    def _exact_scores(state):
        base = math.fsum(value for turn in state.turns for value in turn.base_logprobs)
        proposal = math.fsum(
            value for turn in state.turns for value in turn.proposal_logprobs)
        if state.partial is not None:
            base += math.fsum(state.partial.base_logprobs)
            proposal += math.fsum(state.partial.proposal_logprobs)
        return base, proposal

    @staticmethod
    def _response_boundary_diagnostic(raw):
        return {
            'has_think_close': '</think>' in raw,
            'has_message_end': ('<|im_end|>' in raw or '<|endoftext|>' in raw),
            'has_commands_marker': '"commands"' in raw,
            'head': raw[:256],
            'tail': raw[-256:],
        }

    def _selected_partial_diagnostic(self, state, model):
        if state.partial is None:
            return None
        raw = model.tokenizer.decode(
            state.partial.token_ids, skip_special_tokens=False)
        return {
            'token_count': len(state.partial.token_ids),
            **self._response_boundary_diagnostic(raw),
        }

    @staticmethod
    def _partial_from_turn(turn, offset):
        ids = list(turn.response.completion_token_ids or [])
        if not 0 <= offset < len(ids):
            raise ValueError('turn-local token cut is out of range')
        return PartialPolicyTurn(
            input_prompt=turn.input_prompt,
            token_ids=ids[:offset],
            base_logprobs=list(turn.base_logprobs[:offset]),
            proposal_logprobs=list(turn.proposal_logprobs[:offset]),
            seed=turn.seed,
            target_logprobs=((turn.response.extra or {}).get('target_logprobs') or [])[:offset]
                if 'target_logprobs' in (turn.response.extra or {}) else None,
        )

    @classmethod
    def _restorable_token_cuts(cls, state):
        """Policy-token positions whose pre-action environment can be restored."""
        cuts = []
        cursor = 0
        for index, turn in enumerate(state.turns):
            length = len(turn.response.completion_token_ids or [])
            if state.checkpoints[index].image is not None:
                cuts.extend(range(cursor, cursor + length))
            cursor += length
        if state.partial is not None and state.checkpoints[-1].image is not None:
            cuts.extend(range(cursor, cursor + len(state.partial.token_ids)))
        return cuts

    @classmethod
    def _prefix_at_token_cut(cls, state, cut):
        """Retain exactly ``cut`` policy tokens and their pre-action snapshot."""
        total = cls._exact_token_count(state)
        if not 0 <= cut < total:
            raise ValueError(f'token cut {cut} is outside [0, {total})')
        cursor = 0
        for index, turn in enumerate(state.turns):
            length = len(turn.response.completion_token_ids or [])
            if cut < cursor + length:
                return ExactPolicyState(
                    turns=list(state.turns[:index]),
                    checkpoints=list(state.checkpoints[:index + 1]),
                    partial=cls._partial_from_turn(turn, cut - cursor),
                )
            cursor += length
        partial = state.partial
        if partial is None:
            raise AssertionError('token cut was not located in the trajectory')
        offset = cut - cursor
        if not 0 <= offset < len(partial.token_ids):
            raise AssertionError('token cut was not located in the partial turn')
        return ExactPolicyState(
            turns=list(state.turns),
            checkpoints=list(state.checkpoints),
            partial=PartialPolicyTurn(
                input_prompt=partial.input_prompt,
                token_ids=list(partial.token_ids[:offset]),
                base_logprobs=list(partial.base_logprobs[:offset]),
                proposal_logprobs=list(partial.proposal_logprobs[:offset]),
                seed=partial.seed,
                target_logprobs=(partial.target_logprobs[:offset]
                                if partial.target_logprobs is not None else None),
            ),
        )

    def _turn_from_response(self, response, prompt, seed):
        status = (response.extra or {}).get('generation_status', 'complete')
        if status == 'complete':
            commands, complete, feedback, analysis, plan = self._parse(response)
        else:
            if status == 'incomplete_reasoning':
                raw = response.reasoning_content or ''
                self._event(
                    'exact_token_invalid_terminal_response',
                    generation_status=status,
                    token_count=len(response.completion_token_ids or []),
                    **self._response_boundary_diagnostic(raw),
                )
            commands, complete, analysis, plan = [], False, '', ''
            feedback = (
                f'ERROR: Assistant response stopped without an executable action '
                f'({status}). No commands were executed. Keep the next response '
                'concise and return complete action JSON.'
            )
        _, _, base, proposal = self._turn_scores(response)
        self._sample_serial += 1
        return RecordedActionTurn(
            commands=commands,
            complete=complete,
            feedback=feedback,
            analysis=analysis,
            plan=plan,
            response=response,
            base_logprobs=base,
            proposal_logprobs=proposal,
            sample_id=self._sample_serial,
            input_prompt=prompt,
            seed=seed,
        )

    async def _extend_exact_state(
            self, state, target_tokens, index, session, root_chat, root_prompt,
            seed, responses, retain):
        state = ExactPolicyState(
            list(state.turns), list(state.checkpoints), state.partial)
        while (self._exact_token_count(state) < target_tokens
               and not (state.turns and state.turns[-1].terminal)):
            self._require_sampling_budget('before_exact_token_generation')
            if retain:
                self._incumbent_phase = 'generation'
                self._incumbent_session = session
            chat, prompt, pending = self._context_for_state(
                root_chat, root_prompt, state.turns)
            partial = state.partial or PartialPolicyTurn(prompt, [], [], [], seed)
            if partial.input_prompt != prompt:
                raise RuntimeError('partial response policy context changed')
            model = chat._model
            prepare_action = getattr(self, '_prepare_action_generation', None)
            if prepare_action is not None and state.partial is None:
                prepare_action(state, model, pending)
            if not hasattr(model, 'continue_action_response'):
                raise RuntimeError('LLM backend does not support exact partial-response continuation')
            remaining = target_tokens - self._exact_token_count(state)
            per_turn_remaining = model.max_tokens - len(partial.token_ids)
            if per_turn_remaining <= 0:
                raise IncompleteGenerationError(
                    'Per-turn token limit reached before an executable action')
            allowance = min(remaining, per_turn_remaining)
            target_kwargs = ({'prefix_target_logprobs': partial.target_logprobs}
                             if getattr(model, 'supports_experience_target', False) else {})
            response = await self._run_with_sampling_budget(
                model.continue_action_response(
                    prompt=prompt,
                    message_history=chat.messages,
                    prefix_token_ids=partial.token_ids,
                    prefix_proposal_logprobs=partial.proposal_logprobs,
                    prefix_base_logprobs=partial.base_logprobs,
                    max_new_tokens=allowance,
                    sampling_temperature=self._proposal_temperature,
                    seed=seed + self._exact_token_count(state),
                    **target_kwargs,
                ),
                'exact_token_generation',
            )
            responses.append(response)
            status = (response.extra or {}).get('generation_status', 'complete')
            new_tokens = len(response.completion_token_ids or []) - len(partial.token_ids)
            if new_tokens <= 0:
                raise RuntimeError('LLM continuation returned no new tokens')
            ledger = getattr(self, '_decode_ledger', None)
            if ledger is not None:
                ledger.charge(new_tokens, retain)
            capped_no_action = (
                status == 'length'
                and (
                    len(response.completion_token_ids or []) >= model.max_tokens
                    or new_tokens < allowance
                )
            )
            repetitive = status == 'length' and repetitive_token_tail(
                response.completion_token_ids or [],
                getattr(self, '_exact_repetition_tail_tokens', 0))
            if repetitive:
                self._event('exact_token_repetition_stopped', incumbent=retain,
                            turn_tokens=len(response.completion_token_ids or []),
                            new_tokens=new_tokens)
                capped_no_action = True
            if capped_no_action and not retain and getattr(self, '_exact_reject_capped_proposals', False):
                raise IncompleteGenerationError('Proposal stopped without an executable action')
            if status == 'length' and not capped_no_action:
                dual = response.extra['dual_logprobs']
                state.partial = PartialPolicyTurn(
                    input_prompt=prompt,
                    token_ids=list(response.completion_token_ids or []),
                    base_logprobs=list(dual['base_logprobs']),
                    proposal_logprobs=list(dual['proposal_logprobs']),
                    seed=seed,
                    target_logprobs=(list(response.extra['target_logprobs'])
                                    if 'target_logprobs' in response.extra else None),
                )
                if self._exact_token_count(state) != target_tokens:
                    raise IncompleteGenerationError(
                        'Per-turn token limit was exhausted before the stage boundary')
                self._event('exact_token_stage_cut', token_count=target_tokens,
                            turn_index=len(state.turns),
                            turn_token_offset=len(state.partial.token_ids))
                break

            if capped_no_action:
                self._event(
                    'exact_token_capped_turn_no_action',
                    token_count=self._exact_token_count(state)
                    + len(response.completion_token_ids or []) - len(partial.token_ids),
                    turn_index=len(state.turns),
                    turn_tokens=len(response.completion_token_ids or []),
                    incumbent=retain,
                    reason='periodic_token_tail' if repetitive else 'per_turn_limit',
                    **self._response_boundary_diagnostic(
                        model.tokenizer.decode(
                            response.completion_token_ids, skip_special_tokens=False)),
                )

            select_action = getattr(self, '_select_action_response', None)
            if select_action is not None and retain and status == 'complete':
                response = await select_action(state, chat, prompt, response, pending)
            turn = self._turn_from_response(response, prompt, seed)
            self._turn_work = None
            pre_action_checkpoint = state.checkpoints[-1]
            cache_key = self._transition_cache_key(pre_action_checkpoint, turn, pending)
            cached = None if retain or cache_key is None else self._transition_cache.get(cache_key)
            if retain:
                self._incumbent_phase = 'action'
                self._incumbent_session = session
                self._incumbent_dirty = any(
                    command.keystrokes for command in turn.commands)
                self._pending_action_turn = turn
            if cached is not None:
                session = await self._fork_checkpoint(
                    self._branches, index, cached.checkpoint, self._exact_hostname)
                self._cached_proposal_session = session
                self._turn_work = []
                self._transition_cache.move_to_end(cache_key)
                self._event('tool_transition_cache_hit', sample_id=turn.sample_id,
                            source_sample_id=cached.checkpoint.sample_id,
                            pre_action_image=pre_action_checkpoint.image,
                            post_action_image=cached.checkpoint.image,
                            commands=len(turn.commands))
            prompt, pending, terminal = await self._run_with_sampling_budget(
                self._advance_turn_in_branch(
                    turn, session, pending,
                    execution_result=(False, cached.terminal_output) if cached else None),
                'exact_token_action')
            state.turns.append(turn)
            state.partial = None
            # Publish the live turn before attempting a snapshot.  If the turn
            # left process state running, _save_checkpoint returns an explicit
            # non-forkable boundary and the incumbent can keep interacting with
            # that same process on its next turn.
            state.checkpoints.append(ArtifactCheckpoint(
                None, state.checkpoints[-1].cwd, turn.sample_id))
            if retain:
                self._retain(state.turns, state.checkpoints, index)
                self._incumbent_phase = 'checkpoint'
            try:
                if capped_no_action:
                    state.checkpoints[-1] = ArtifactCheckpoint(
                        pre_action_checkpoint.image, pre_action_checkpoint.cwd,
                        turn.sample_id, pre_action_checkpoint.tmux_prefix_pending)
                elif cached is not None:
                    state.checkpoints[-1] = ArtifactCheckpoint(
                        cached.checkpoint.image, cached.checkpoint.cwd, turn.sample_id,
                        cached.checkpoint.tmux_prefix_pending)
                else:
                    state.checkpoints[-1] = await self._save_checkpoint(
                        self._branches, index, session, turn.sample_id)
            except AgentBayTransportError as error:
                self._event(
                    'checkpoint_deferred', sample_id=turn.sample_id,
                    reason='checkpoint_transport_failure', branch_index=index,
                    message=str(error),
                )
            if cached is None:
                self._remember_tool_transition(cache_key, turn, state.checkpoints[-1])
            if retain:
                self._retain(state.turns, state.checkpoints, index)
                self._incumbent_phase = 'idle'
            if terminal:
                self._archive_completed(state.turns, state.checkpoints, live_index=index)
                break
        return state

    async def _extend_incumbent_exact_state(
            self, state, target_tokens, index, session, root_chat, root_prompt,
            responses):
        """Reject a capped non-action turn and redraw it from the same live state."""
        max_attempts = getattr(self, '_incumbent_generation_attempts', 2)
        for attempt in range(max_attempts):
            seed = self._seed(self._stage, -attempt)
            try:
                return await self._extend_exact_state(
                    state, target_tokens, index, session, root_chat, root_prompt,
                    seed, responses, True,
                )
            except IncompleteGenerationError as error:
                if 'Per-turn token limit' not in str(error):
                    raise
                self._event(
                    'exact_token_incumbent_redraw',
                    attempt=attempt + 1,
                    max_attempts=max_attempts,
                    target_tokens=target_tokens,
                    discarded_partial_turn_tokens=root_chat._model.max_tokens,
                    message=str(error),
                )
                if attempt + 1 >= max_attempts:
                    raise
                # No action from the incomplete turn was executed. Completed
                # actions, their observations, and the live environment are
                # already published through _retain, so only the partial model
                # response must be discarded before changing the seed.
                state = ExactPolicyState(
                    list(self._retained.turns),
                    list(self._retained_checkpoints),
                )
                index = self._retained_index

    async def _search_saved(
            self, branches, root_chat, root_prompt, hostname, session, responses):
        self._exact_hostname = hostname
        state = ExactPolicyState(
            list(self._retained.turns), list(self._retained_checkpoints))
        selected_index = self._retained_index
        while (not (state.turns and state.turns[-1].terminal)
               and (self._block_num is None or self._stage < self._block_num)):
            self._stage += 1
            stage_started = time.monotonic()
            target_tokens = self._exact_token_count(state) + self._block_size
            state = await self._extend_incumbent_exact_state(
                state, target_tokens, selected_index, session, root_chat, root_prompt,
                responses)
            accepts = attempts = failures = budget_skips = 0
            while attempts < self._mcmc_steps:
                iteration = attempts
                current_tokens = self._exact_token_count(state)
                if getattr(self, '_search_disabled_reason', None):
                    self._event('exact_token_mcmc_deferred', iteration=iteration,
                                reason=self._search_disabled_reason)
                    break
                if (getattr(self, '_exact_stop_search_on_terminal', False)
                        and state.turns and state.turns[-1].terminal):
                    self._event('exact_token_mcmc_deferred', iteration=iteration,
                                reason='terminal_incumbent_preserved')
                    break
                # A terminal trajectory is still an MCMC state. The reference
                # kernel completes every update for the reached block before
                # checking EOS; cutting inside its terminal turn can regenerate
                # a different (possibly nonterminal) suffix.
                if current_tokens == 0:
                    break
                if (getattr(self, '_defer_mcmc_while_busy', False)
                        and state.checkpoints[-1].image is None):
                    self._event(
                        'exact_token_mcmc_deferred',
                        reason='incumbent_requires_live_process_state',
                        iteration=iteration,
                        selected_sample_ids=[turn.sample_id for turn in state.turns],
                    )
                    break
                self._require_sampling_budget('before_exact_token_proposal')
                proposal_budget = self._proposal_budget_sec()
                if (proposal_budget is not None
                        and self._proposal_spent_sec >= proposal_budget):
                    self._event(
                        'exact_token_mcmc_deferred',
                        reason='proposal_budget_reserved_for_incumbent',
                        proposal_wall_seconds=self._proposal_spent_sec,
                        proposal_budget_sec=proposal_budget,
                        iteration=iteration,
                    )
                    break
                if state.checkpoints[-1].image is None:
                    self._event(
                        'exact_token_live_incumbent_preserved',
                        reason='fork_only_from_restorable_prefix_keep_live_incumbent',
                        iteration=iteration,
                        selected_sample_ids=[turn.sample_id for turn in state.turns],
                    )
                current_cuts = self._restorable_token_cuts(state)
                if not current_cuts:
                    self._event(
                        'exact_token_mcmc_deferred',
                        reason='no_restorable_policy_token_cut',
                        iteration=iteration,
                        selected_sample_ids=[turn.sample_id for turn in state.turns],
                    )
                    break
                cut, forward_cut_probability = self._draw_state_cut(state, current_cuts)
                ledger = getattr(self, '_decode_ledger', None)
                # Reserve the entire suffix before any fork/generation. Failed
                # and rejected proposals are charged too; never interrupt an
                # executable incumbent just to fit a search budget.
                if ledger is not None and not ledger.allows(target_tokens - cut):
                    attempts += 1
                    budget_skips += 1
                    self._event('exact_token_proposal_budget_skip', iteration=iteration,
                                token_cut=cut, maximum_new_tokens=target_tokens - cut,
                                **ledger.summary())
                    continue
                prefix = self._prefix_at_token_cut(state, cut)
                other = 1 - selected_index
                proposal_started = time.monotonic()
                attempts += 1
                try:
                    allowance = self._proposal_allowance_sec()
                    async with asyncio.timeout(allowance):
                        await self._environment._pause_branch_parent(
                            branches.branch_containers[selected_index])
                        proposed_session = await self._fork_checkpoint(
                            branches, other, prefix.checkpoints[-1], hostname)
                        self._cached_proposal_session = None
                        proposed = await self._extend_exact_state(
                            prefix, target_tokens, other, proposed_session,
                            root_chat, root_prompt,
                            self._seed(
                                self._stage,
                                iteration + 1,
                            ),
                            responses,
                            False,
                        )
                        proposed_session = self._cached_proposal_session or proposed_session
                except IncompleteGenerationError as error:
                    failures += 1
                    self._event('exact_token_proposal_failed', iteration=iteration,
                                token_cut=cut, reason=type(error).__name__, message=str(error),
                                proposal_wall_seconds=time.monotonic() - proposal_started,
                                counted_as_mh_attempt=True, accepted=False,
                                outcome='invalid_generation_self_transition')
                    await self._environment._unpause_branch_parent(
                        branches.branch_containers[selected_index])
                    continue
                except TimeoutError as error:
                    await self._environment._unpause_branch_parent(
                        branches.branch_containers[selected_index])
                    deadline = getattr(self, '_sampling_deadline', None)
                    if (getattr(self, '_exact_continue_after_proposal_timeout', False)
                            and (deadline is None or time.monotonic() < deadline)):
                        failures += 1
                        self._record_exact_proposal_timeout(
                            error, iteration, cut, time.monotonic() - proposal_started)
                        continue
                    self._event('exact_token_proposal_aborted', iteration=iteration,
                                token_cut=cut, reason=type(error).__name__, message=str(error))
                    raise
                except RuntimeError as error:
                    self._event('exact_token_proposal_aborted', iteration=iteration,
                                token_cut=cut, reason=type(error).__name__, message=str(error))
                    await self._environment._unpause_branch_parent(
                        branches.branch_containers[selected_index])
                    raise
                finally:
                    self._proposal_spent_sec += time.monotonic() - proposal_started
                prepare_scores = getattr(self, '_prepare_exact_comparison', None)
                if prepare_scores is not None:
                    await prepare_scores(state, proposed)
                current_base, current_proposal = self._exact_scores(state)
                proposed_base, proposed_proposal = self._exact_scores(proposed)
                proposed_tokens = self._exact_token_count(proposed)
                proposed_cuts = self._restorable_token_cuts(proposed)
                if not proposed_cuts:
                    raise RuntimeError('proposal lost the restorable cut used to create it')
                reverse_cut_probability = self._state_cut_probability(proposed, cut, proposed_cuts)
                ratio = log_mh_ratio(
                    self._fixed_alpha, current_base, proposed_base,
                    current_proposal, proposed_proposal,
                    forward_cut_probability, reverse_cut_probability)
                log_uniform = math.log(max(self._rng.random(), 1e-300))
                accepted = log_uniform < min(0.0, ratio)
                self._event(
                    'exact_token_proposal', iteration=iteration, token_cut=cut,
                    cut_turn_index=len(prefix.turns),
                    cut_turn_offset=(len(prefix.partial.token_ids)
                                     if prefix.partial is not None else None),
                    current_tokens=current_tokens, proposed_tokens=proposed_tokens,
                    current_base=current_base, proposed_base=proposed_base,
                    current_proposal=current_proposal,
                    proposed_proposal=proposed_proposal,
                    current_restorable_token_cuts=len(current_cuts),
                    proposed_restorable_token_cuts=len(proposed_cuts),
                    forward_cut_probability=forward_cut_probability,
                    reverse_cut_probability=reverse_cut_probability,
                    log_acceptance_ratio=ratio, log_uniform=log_uniform,
                    accepted=accepted,
                    proposal_wall_seconds=time.monotonic() - proposal_started,
                )
                if accepted:
                    state = proposed
                    selected_index, session = other, proposed_session
                    self._retain(state.turns, state.checkpoints, selected_index)
                    accepts += 1
                else:
                    await self._environment._unpause_branch_parent(
                        branches.branch_containers[selected_index])
                await self._collect_checkpoints(state.checkpoints)
            row = dict(
                stage=self._stage,
                block_size_tokens=self._block_size,
                target_tokens=target_tokens,
                total_tokens=self._exact_token_count(state),
                total_turns=len(state.turns),
                partial_turn_tokens=(len(state.partial.token_ids)
                                     if state.partial is not None else 0),
                terminal=bool(state.turns and state.turns[-1].terminal),
                accepts=accepts, mh_attempts=attempts,
                configured_mcmc_steps=self._mcmc_steps,
                mcmc_complete=(attempts == self._mcmc_steps and budget_skips == 0),
                auxiliary_draws_complete=(attempts == self._mcmc_steps),
                proposal_failures=failures,
                proposal_budget_skips=budget_skips,
                scored_proposals=attempts - failures - budget_skips,
                acceptance_rate=accepts / attempts if attempts else None,
                stage_wall_seconds=time.monotonic() - stage_started,
                selected_sample_ids=[turn.sample_id for turn in state.turns],
                selected_partial_diagnostic=self._selected_partial_diagnostic(
                    state, root_chat._model if state.partial is not None else None),
            )
            if getattr(self, '_decode_ledger', None) is not None:
                row.update(self._decode_ledger.summary())
            self._diagnostics.append(row)
            self._event('exact_token_stage_selected', **row)

        if not (state.turns and state.turns[-1].terminal):
            raise IncompleteGenerationError(
                'Exact token budget ended before the Agent reached a terminal state')
        if state.partial is not None:
            raise AssertionError('terminal exact-token state cannot contain a partial response')
        self._retain(state.turns, state.checkpoints, selected_index)

    def _record_exact_proposal_timeout(self, error, iteration, cut, elapsed):
        self._search_disabled_reason = 'proposal_timeout_continue_incumbent'
        self._event('exact_token_proposal_failed', iteration=iteration,
                    token_cut=cut, reason=type(error).__name__, message=str(error),
                    counted_as_mh_attempt=True, accepted=False,
                    outcome='search_disabled_continue_live_incumbent',
                    proposal_wall_seconds=elapsed)

    async def run(self, instruction, environment, context):
        try:
            await super().run(instruction, environment, context)
        finally:
            details = (context.metadata or {}).get('cumulative_mcmc_power', {})
            details.update(
                paper_target_preserved=(
                    'not_claimed_under_history_dependent_decode_budget'
                    if self._decode_ledger.proposal_multiplier is not None else
                    'conditional_on_restore_and_fixed_horizon_assumptions'),
                paper_proposal_temperature_preserved=math.isclose(
                    self._proposal_temperature, 1.0 / self._fixed_alpha,
                    rel_tol=0, abs_tol=1e-12),
                exact_sequence_power_target=False,
                exactness_limitations=[
                    'filesystem_only_restore', 'state_dependent_busy_defer',
                    'finite_stage_mixing', 'adaptive_terminal_stopping',
                    'capped_invalid_turn_is_agent_noop_with_feedback',
                    *(['decode_credit_gating_and_history_dependent_compute_allocation']
                      if self._decode_ledger.proposal_multiplier is not None else []),
                    *(['cached_tool_results_assume_deterministic_environment_given_snapshot_and_action']
                      if self._transition_cache_size else []),
                ],
                capped_turn_policy='score_tokens_no_command_feedback_reuse_checkpoint',
                transition_cache_size=self._transition_cache_size,
                exact_cut_window=self._exact_cut_window,
                exact_global_cut_probability=self._exact_global_cut_probability,
                exact_scale_global_by_length=self._exact_scale_global_by_length,
                decode_cost=self._decode_ledger.summary(),
                budgeted_output_is_exact_power_sample=False,
                policy_token_definition='reasoning_plus_serialized_action',
                observation_token_role='conditioning_only_not_counted_or_scored',
                paper_token_cut_space_preserved=False,
                adaptation_boundary='restorable_policy_token_position',
                environment_assumption=(
                    'live_incumbent_continuation_with_filesystem_snapshots_at_'
                    'quiescent_turn_boundaries'
                ),
                proposal_failure_policy=self._proposal_failure_policy_name,
                max_proposal_failures_per_stage=self._max_proposal_failures_per_stage,
                mcmc_step_accounting=self._mcmc_step_accounting,
                terminal_candidates_archived=False,
                final_output_method='retained_mh_incumbent',
                post_mh_selector=False,
            )


class AgentTrajectoryPowerReview(TrajectoryMCMCReview):
    """Length-stable Agent-turn search with generic terminal-candidate review.

    This is deliberately not labeled exact sequence-power MCMC. Incumbent turns
    use the base Agent policy while suffix proposals use the sharpened policy;
    turn-mean scoring avoids making response verbosity the dominant signal.
    """

    ARM = 'agent_trajectory_power_review'

    def __init__(self, *args, **kwargs):
        kwargs['final_candidate_selection'] = True
        super().__init__(*args, **kwargs)
        invalid = []
        if self._token_block_mode:
            invalid.append('token_block_mode must be false')
        if self._trajectory_score_mode != 'turn_mean':
            invalid.append('trajectory_score_mode must be turn_mean')
        if self._length_normalize_scores:
            invalid.append('length_normalize_scores must be false')
        if invalid:
            raise ValueError('Agent trajectory kernel: ' + '; '.join(invalid))

    @classmethod
    def name(cls):
        return 'agent-trajectory-power-review'

    def version(self):
        return '2026.09.17.1'

    async def run(self, instruction, environment, context):
        try:
            await super().run(instruction, environment, context)
        finally:
            details = (context.metadata or {}).get('cumulative_mcmc_power', {})
            details.update(
                incumbent_temperature=self._incumbent_temperature,
                proposal_temperature=self._proposal_temperature,
                length_control='per_turn_behavior_corrected_mean_base_logprob_tilt',
                exact_sequence_power_target=False,
                terminal_candidates_archived=True,
                terminal_selection='generic_task_contract_review',
            )
