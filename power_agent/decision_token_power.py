"""Decision-aware proposals within the original token-level power MH sampler.

No trajectory pool, judge, reranking, or correctness-dependent weights. The
power exponent is fixed throughout each run. Finite stagewise sampling and
Agent environment restoration retain the original implementation's limits.
"""

from power_agent.decision_cut_kernel import decision_cut_probabilities
from power_agent.temperature_token_power import TemperatureTokenPower


class DecisionTokenPower(TemperatureTokenPower):
    def __init__(self, *args, decision_cut_masses=(.02, .28, .4, .3),
                 decision_cut_windows=(2048, 8192, 32768),
                 decision_surprise_window=8192, decision_boundary_limit=4, **kwargs):
        self._decision_cut_masses = tuple(float(v) for v in decision_cut_masses)
        self._decision_cut_windows = tuple(int(v) for v in decision_cut_windows)
        self._decision_surprise_window = int(decision_surprise_window)
        self._decision_boundary_limit = int(decision_boundary_limit)
        if (len(self._decision_cut_masses) != 4
                or self._decision_cut_masses[0] <= 0
                or any(v < 0 for v in self._decision_cut_masses)
                or abs(sum(self._decision_cut_masses) - 1) > 1e-12):
            raise ValueError('four nonnegative cut masses must sum to one; uniform mass must be positive')
        if not self._decision_cut_windows or any(v <= 0 for v in self._decision_cut_windows):
            raise ValueError('decision cut windows must be positive')
        if self._decision_surprise_window <= 0 or self._decision_boundary_limit <= 0:
            raise ValueError('surprise window and boundary limit must be positive')
        super().__init__(*args, **kwargs)

    @classmethod
    def name(cls):
        return 'decision-token-power-mh'

    def version(self):
        return '2026.10.04.1'

    def _sampling_target(self):
        return 'agent_policy_power_target_with_decision_aware_auxiliary_token_cuts_conditional_on_restore_assumptions'

    def _decision_boundaries(self, state):
        cursor = 0
        boundaries = []
        total = self._exact_token_count(state)
        for index, turn in enumerate(state.turns):
            if cursor < total and state.checkpoints[index].image is not None:
                boundaries.append(cursor)
            cursor += len(turn.response.completion_token_ids or [])
        if state.partial is not None and cursor < total and state.checkpoints[-1].image is not None:
            boundaries.append(cursor)
        return boundaries

    def _decision_law(self, state, cuts):
        scores = [score for turn in state.turns for score in turn.base_logprobs]
        if state.partial is not None:
            scores.extend(state.partial.base_logprobs)
        return decision_cut_probabilities(
            cuts, self._exact_token_count(state), scores,
            self._decision_boundaries(state), self._decision_cut_windows,
            self._decision_cut_masses, self._decision_surprise_window,
            self._decision_boundary_limit)

    def _state_cut_probability(self, state, cut, cuts):
        return self._decision_law(state, cuts).get(cut, 0.)

    def _draw_state_cut(self, state, cuts):
        law = self._decision_law(state, cuts)
        cut = self._rng.choices(cuts, weights=[law[c] for c in cuts], k=1)[0]
        self._event('decision_token_cut_draw', token_cut=cut,
                    total_tokens=self._exact_token_count(state),
                    is_action_boundary=cut in self._decision_boundaries(state),
                    restorable_action_boundaries=len(self._decision_boundaries(state)),
                    suffix_tokens=self._exact_token_count(state) - cut,
                    forward_cut_probability=law[cut])
        return cut, law[cut]

    def _retain(self, turns, checkpoints, index):
        previous = getattr(self, '_retained', None)
        old_commands = [tuple(c.keystrokes for c in t.commands)
                        for t in previous.turns] if previous is not None else []
        new_commands = [tuple(c.keystrokes for c in t.commands) for t in turns]
        super()._retain(turns, checkpoints, index)
        first_changed = next((i for i in range(min(len(old_commands), len(new_commands)))
                              if old_commands[i] != new_commands[i]), None)
        if first_changed is not None or len(new_commands) < len(old_commands):
            self._event('decision_retained_command_revision',
                        first_changed_turn=(first_changed if first_changed is not None
                                            else len(new_commands)),
                        previous_turns=len(old_commands), retained_turns=len(new_commands))

    async def run(self, instruction, environment, context):
        try:
            await super().run(instruction, environment, context)
        finally:
            details = (context.metadata or {}).get('cumulative_mcmc_power', {})
            details.update(experiment_arm='v73_decision_aware_original_token_mh',
                           cut_masses=self._decision_cut_masses,
                           cut_windows=self._decision_cut_windows,
                           surprise_window=self._decision_surprise_window,
                           boundary_limit=self._decision_boundary_limit,
                           uncertainty_proxy='sampled_token_positive_surprisal_jump_not_entropy',
                           power_exponent_fixed=True, mh_acceptance_rule_unchanged=True,
                           state_dependent_cut_reverse_correction=True,
                           final_output_method='retained_token_mh_state',
                           review_enabled=False, hidden_verifier_used_online=False,
                           exact_global_sample_claim=False)
