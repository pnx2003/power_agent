"""Frozen experience MH with bounded rewinds and limited transient-timeout retries."""

from power_agent.diagnostic_experience_power import DiagnosticExperiencePower, TotalDecodeExhausted
from power_agent.experience_sampling_ablation import SamplingComputeLLM
from power_agent.practical_experience_agent import WORK_PROTOCOL, action_counts


MODES = ('memory_mh', 'mixed_mh', 'guide')


class PracticalExperienceMH(DiagnosticExperiencePower):
    LLM_CLASS = SamplingComputeLLM

    def __init__(self, *args, sampling_mode='memory_mh', mh_rewind_tokens=2048,
                 mh_timeout_retries=2, meaningful_action_limit=128,
                 mh_finishing_reserve_tokens=8192, **kwargs):
        if sampling_mode not in MODES:
            raise ValueError('unknown experience MH mode')
        self.sampling_mode = sampling_mode
        self._mh_rewind_tokens = int(mh_rewind_tokens)
        self._mh_timeout_retries = int(mh_timeout_retries)
        self._mh_timeouts = 0
        self._meaningful_action_limit = int(meaningful_action_limit)
        self._mh_finishing_reserve_tokens = int(mh_finishing_reserve_tokens)
        if min(self._mh_rewind_tokens, self._meaningful_action_limit, self._mh_finishing_reserve_tokens) < 1 or self._mh_timeout_retries < 0:
            raise ValueError('invalid experience MH limits')
        alpha, beta = (1., 1.) if sampling_mode == 'guide' else (1.5, .5 if sampling_mode == 'mixed_mh' else 1.5)
        kwargs.update(diagnostic_arm='guide' if sampling_mode == 'guide' else 'mh',
            fixed_alpha=alpha, experience_beta=beta, max_turns=1000000,
            proposal_temperature=1., incumbent_temperature=1.,
            public_review_limit=0, exact_stop_search_on_terminal=True,
            exact_continue_after_proposal_timeout=True)
        super().__init__(*args, **kwargs)
        self._llm.sampling_compute = {}

    def version(self):
        return '2026.10.09-v82'

    def _sampling_target(self):
        return {'memory_mh': 'p_frozen_training_memory^1.5',
                'mixed_mh': 'p_original^1.0 * p_frozen_training_memory^0.5',
                'guide': 'single_frozen_memory_policy'}[self.sampling_mode]

    def _restorable_token_cuts(self, state):
        cuts = super()._restorable_token_cuts(state)
        minimum = self._exact_token_count(state)-self._mh_rewind_tokens
        # Apply the same state-defined support to the forward and reverse law.
        # An empty local support defers MH instead of replaying an old build.
        return [cut for cut in cuts if cut >= minimum]

    def _require_sampling_budget(self, boundary):
        if (self._mcmc_steps and not self._search_disabled_reason
                and self.returned_budget.limit-self.returned_budget.used <= self._mh_finishing_reserve_tokens):
            self._search_disabled_reason = 'finishing_decode_reserve'
            self._event('experience_mh_finishing_reserve', remaining_tokens=self.returned_budget.limit-self.returned_budget.used,
                        policy='stop_new_MH_proposals_preserve_live_actor')
        super()._require_sampling_budget(boundary)
        turns = getattr(getattr(self, '_retained', None), 'turns', [])
        actions, _ = action_counts(turns)
        confirming = bool(turns and getattr(turns[-1], 'pending_completion_after', False))
        if actions >= self._meaningful_action_limit and not confirming:
            raise TotalDecodeExhausted('meaningful_action_limit')

    def _record_exact_proposal_timeout(self, error, iteration, cut, elapsed):
        self._mh_timeouts += 1
        if self._mh_timeouts > self._mh_timeout_retries:
            return super()._record_exact_proposal_timeout(error, iteration, cut, elapsed)
        self._event('exact_token_proposal_failed', iteration=iteration,
                    token_cut=cut, reason=type(error).__name__, message=str(error),
                    counted_as_mh_attempt=True, accepted=False,
                    outcome='timeout_self_transition_retry_next_stage',
                    timeout_count=self._mh_timeouts, timeout_retries=self._mh_timeout_retries,
                    proposal_wall_seconds=elapsed)

    async def _run_agent_loop(self, initial_prompt, chat, original_instruction=''):
        # Freeze the protocol and retrieved guide for the entire chain. Actual
        # budget consumption must not rewrite a partial prompt or its reverse q.
        instruction = original_instruction or initial_prompt
        return await super()._run_agent_loop(initial_prompt+WORK_PROTOCOL, chat, instruction)

    async def run(self, instruction, environment, context):
        self._event('practical_experience_mh_configuration', mode=self.sampling_mode,
                    target=self._sampling_target(), mcmc_steps=self._mcmc_steps,
                    rewind_limit_tokens=self._mh_rewind_tokens,
                    timeout_retries=self._mh_timeout_retries,
                    meaningful_action_limit=self._meaningful_action_limit,
                    finishing_reserve_tokens=self._mh_finishing_reserve_tokens,
                    guide_frozen_inside_chain=True, public_review_limit=0,
                    acceptance='target_delta_plus_actual_proposal_q_ratio_plus_reverse_cut_ratio',
                    hidden_verifier_used_online=False)
        try:
            return await super().run(instruction, environment, context)
        finally:
            diagnostics = getattr(self, '_diagnostics', [])
            turns = getattr(getattr(self, '_retained', None), 'turns', [])
            actions, polls = action_counts(turns)
            details = dict(mode=self.sampling_mode, target=self._sampling_target(),
                configured_mcmc_steps=self._mcmc_steps, actions=actions, polls=polls,
                scored_proposals=sum(d.get('scored_proposals', 0) for d in diagnostics),
                accepted_proposals=sum(d.get('accepts', 0) for d in diagnostics),
                proposal_timeouts=self._mh_timeouts, returned_tokens=self.returned_budget.used,
                total_token_limit=self.returned_budget.limit,
                sampling_compute=dict(self._llm.sampling_compute),
                exact_global_sample_claim=False)
            context.metadata['v82_practical_experience_mh'] = details
            self._event('practical_experience_mh_summary', **details)
