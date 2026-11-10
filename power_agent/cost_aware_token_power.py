"""Original token power MH with cost-aware structural cut proposals."""

from power_agent.cost_aware_cut_kernel import cost_aware_cut_probabilities, public_failure_hint
from power_agent.executable_token_power import ExecutableTokenPower
from power_agent.temperature_token_power import TemperatureTokenPower


class CostAwareTokenPower(ExecutableTokenPower):
    def __init__(self, *args, cost_cut_local_window=2048, cost_cut_execution_scale=4096,
                 cost_cut_write_scale=8192, cost_cut_failure_scale=8192, **kwargs):
        self._cost_cut_parameters = tuple(int(v) for v in (cost_cut_local_window,
            cost_cut_execution_scale, cost_cut_write_scale, cost_cut_failure_scale))
        if any(v <= 0 for v in self._cost_cut_parameters):
            raise ValueError('cut windows and cost scales must be positive')
        super().__init__(*args, **kwargs)

    @classmethod
    def name(cls):
        return 'cost-aware-token-power-mh'

    def version(self):
        return '2026.10.04.3'

    def _sampling_target(self):
        return 'agent_policy_power_target_with_cost_aware_auxiliary_token_cuts_conditional_on_restore_assumptions'

    def _failure_boundaries(self, state):
        cursor = 0
        boundaries = []
        total = self._exact_token_count(state)
        for index, turn in enumerate(state.turns):
            if (cursor < total and state.checkpoints[index].image is not None
                    and any(c.keystrokes.strip() for c in turn.commands)
                    and public_failure_hint(turn.terminal_output)):
                boundaries.append(cursor)
            cursor += len(turn.response.completion_token_ids or [])
        return boundaries

    def _executable_law(self, state, cuts):
        scores = [score for turn in state.turns for score in turn.base_logprobs]
        if state.partial is not None:
            scores.extend(state.partial.base_logprobs)
        execution, writes, _, _ = self._executable_boundaries(state)
        return cost_aware_cut_probabilities(cuts, self._exact_token_count(state), scores,
            execution, writes, self._failure_boundaries(state), *self._cost_cut_parameters)

    def _draw_state_cut(self, state, cuts):
        cut, probability = super()._draw_state_cut(state, cuts)
        execution, writes, empty, partial = self._executable_boundaries(state)
        total = self._exact_token_count(state)
        self._event('cost_aware_token_cut_draw', token_cut=cut, total_tokens=total,
                    rewound_tokens=total-cut, forward_cut_probability=probability,
                    is_execution_boundary=cut in execution and cut != partial,
                    is_write_boundary=cut in writes, is_empty_boundary=cut in empty,
                    is_partial_boundary=cut == partial,
                    is_public_failure_boundary=cut in self._failure_boundaries(state),
                    global_mass=.02*min(1., self._cost_cut_parameters[0]/max(1,total)))
        return cut, probability

    async def _save_checkpoint(self, branches, index, session, sample_id):
        try:
            return await super()._save_checkpoint(branches, index, session, sample_id)
        except RuntimeError as error:
            if not str(error).startswith('Could not capture checkpoint cwd:'):
                raise
            # Observed v74 failure: cwd was queried after the terminal pane died.
            # Existing terminal recovery keeps the container and reports lost
            # shell variables to the actor. No task commands are replayed.
            await session.ensure_live()
            self._event('checkpoint_cwd_retry_after_terminal_inspection', sample_id=sample_id,
                        branch_index=index, task_commands_replayed=0)
            return await super()._save_checkpoint(branches, index, session, sample_id)

    async def run(self, instruction, environment, context):
        self._event('cost_aware_sampler_configuration', fixed_alpha=self._fixed_alpha,
                    proposal_temperature=self._proposal_temperature,
                    transition_cache_size=self._transition_cache_size,
                    cut_parameters=self._cost_cut_parameters,
                    boundary_thinning='min(1, scale/suffix_tokens)^2; remainder goes local',
                    public_failure_signal='observed_tool_output_hint_only',
                    mh_rule='unchanged_with_reverse_state_cut_correction')
        try:
            # Use the same original MH implementation; bypass v74's arm label.
            await TemperatureTokenPower.run(self, instruction, environment, context)
        finally:
            details = (context.metadata or {}).get('cumulative_mcmc_power', {})
            details.update(experiment_arm='v75_cost_aware_original_token_mh',
                cut_parameters=self._cost_cut_parameters,
                nominal_cut_masses=dict(global_tokens=.02, local_tokens=.33,
                    surprise=.20, execution=.10, writes=.25, public_failure=.10),
                boundary_thinning='min(1,scale/suffix_tokens)^2_without_renormalizing_boundary_mass',
                public_failure_signal='tool_output_regex_hint_not_correctness',
                power_exponent_fixed=True, mh_acceptance_rule_unchanged=True,
                state_dependent_cut_reverse_correction=True, transition_cache_size=0,
                final_output_method='retained_token_mh_state', review_enabled=False,
                hidden_verifier_used_online=False, exact_global_sample_claim=False)
