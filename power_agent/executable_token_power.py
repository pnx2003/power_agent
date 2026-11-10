"""Original token MH with persistent executable/implementation cut support."""

from power_agent.executable_cut_kernel import executable_cut_probabilities, writes_artifact
from power_agent.temperature_token_power import TemperatureTokenPower


def executable_commands(turns, writes_only=False):
    commands = []
    for turn in turns:
        row = tuple(c.keystrokes for c in turn.commands if c.keystrokes.strip())
        if row and (not writes_only or writes_artifact(row)):
            commands.append(row)
    return commands


class ExecutableTokenPower(TemperatureTokenPower):
    def __init__(self, *args, executable_cut_windows=(2048, 8192, 32768),
                 executable_surprise_window=8192, **kwargs):
        self._executable_cut_windows = tuple(int(w) for w in executable_cut_windows)
        self._executable_surprise_window = int(executable_surprise_window)
        if (not self._executable_cut_windows or any(w <= 0 for w in self._executable_cut_windows)
                or self._executable_surprise_window <= 0):
            raise ValueError('cut windows must be positive')
        # Benchmarks, network calls and other live tool observations must execute.
        kwargs['transition_cache_size'] = 0
        super().__init__(*args, **kwargs)

    @classmethod
    def name(cls):
        return 'executable-token-power-mh'

    def version(self):
        return '2026.10.04.2'

    def _sampling_target(self):
        return 'agent_policy_power_target_with_executable_auxiliary_token_cuts_conditional_on_restore_assumptions'

    def _executable_boundaries(self, state):
        cursor = 0
        execution, writes, empty = [], [], []
        total = self._exact_token_count(state)
        for index, turn in enumerate(state.turns):
            if cursor < total and state.checkpoints[index].image is not None:
                commands = [c.keystrokes for c in turn.commands if c.keystrokes.strip()]
                if commands:
                    execution.append(cursor)
                    if writes_artifact(commands):
                        writes.append(cursor)
                else:
                    empty.append(cursor)
            cursor += len(turn.response.completion_token_ids or [])
        partial = (cursor if state.partial is not None and cursor < total
                   and state.checkpoints[-1].image is not None else None)
        if partial is not None:
            execution.append(partial)
        return execution, writes, empty, partial

    def _executable_law(self, state, cuts):
        scores = [score for turn in state.turns for score in turn.base_logprobs]
        if state.partial is not None:
            scores.extend(state.partial.base_logprobs)
        execution, writes, _, _ = self._executable_boundaries(state)
        return executable_cut_probabilities(
            cuts, self._exact_token_count(state), scores, execution, writes,
            self._executable_cut_windows, self._executable_surprise_window)

    def _state_cut_probability(self, state, cut, cuts):
        return self._executable_law(state, cuts).get(cut, 0.)

    def _draw_state_cut(self, state, cuts):
        law = self._executable_law(state, cuts)
        cut = self._rng.choices(cuts, weights=[law[c] for c in cuts], k=1)[0]
        execution, writes, empty, partial = self._executable_boundaries(state)
        self._event('executable_token_cut_draw', token_cut=cut,
                    total_tokens=self._exact_token_count(state),
                    is_execution_boundary=cut in execution and cut != partial,
                    is_write_boundary=cut in writes, is_partial_boundary=cut == partial,
                    is_empty_boundary=cut in empty,
                    execution_boundaries=len(execution), write_boundaries=len(writes),
                    empty_boundaries=len(empty),
                    suffix_tokens=self._exact_token_count(state) - cut,
                    forward_cut_probability=law[cut])
        return cut, law[cut]

    def _retain(self, turns, checkpoints, index):
        previous = getattr(self, '_retained', None)
        old = previous.turns if previous is not None else []
        old_execution, new_execution = executable_commands(old), executable_commands(turns)
        old_writes, new_writes = executable_commands(old, True), executable_commands(turns, True)
        super()._retain(turns, checkpoints, index)
        if previous is not None:
            # Extensions during incumbent growth are not strategy revisions.
            execution_changed = new_execution[:len(old_execution)] != old_execution
            writes_changed = new_writes[:len(old_writes)] != old_writes
            if execution_changed or writes_changed:
                self._event('executable_retained_revision',
                            executable_sequence_changed=execution_changed,
                            write_sequence_changed=writes_changed,
                            previous_executable_turns=len(old_execution),
                            retained_executable_turns=len(new_execution),
                            previous_write_turns=len(old_writes), retained_write_turns=len(new_writes))

    async def run(self, instruction, environment, context):
        self._event('executable_sampler_configuration', fixed_alpha=self._fixed_alpha,
                    proposal_temperature=self._proposal_temperature,
                    transition_cache_size=self._transition_cache_size,
                    historical_boundary_limit=None,
                    cut_masses=dict(uniform=.02, recent=.28, execution=.2, writes=.2, surprise=.3))
        try:
            await super().run(instruction, environment, context)
        finally:
            details = (context.metadata or {}).get('cumulative_mcmc_power', {})
            details.update(experiment_arm='v74_executable_original_token_mh',
                           cut_masses=dict(uniform=.02, recent=.28, execution=.2, writes=.2, surprise=.3),
                           cut_windows=self._executable_cut_windows,
                           surprise_window=self._executable_surprise_window,
                           historical_boundary_limit=None, transition_cache_size=0,
                           write_hint='command_syntax_only_not_success_or_correctness',
                           uncertainty_proxy='sampled_token_positive_surprisal_jump_not_entropy',
                           power_exponent_fixed=True, mh_acceptance_rule_unchanged=True,
                           state_dependent_cut_reverse_correction=True,
                           final_output_method='retained_token_mh_state', review_enabled=False,
                           hidden_verifier_used_online=False, exact_global_sample_claim=False)
