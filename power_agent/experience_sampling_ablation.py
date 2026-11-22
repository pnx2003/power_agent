"""Separate experience-conditioned proposals from sequence-power targets."""

from power_agent.diagnostic_experience_power import DiagnosticExperienceLLM, DiagnosticExperiencePower


ARMS = {'pure': (False, 0.), 'proposal': (True, 0.), 'tilted': (True, .5)}


class SamplingComputeLLM(DiagnosticExperienceLLM):
    async def _generate_suffix_at_temperature(self, prefix_ids, max_new_tokens, usage, temperature):
        fields = ('model_requests', 'proposal_generation_requests', 'base_score_requests',
                  'proposal_generation_time_sec', 'base_score_time_sec')
        before = {key: getattr(usage, key) for key in fields}
        try:
            return await super()._generate_suffix_at_temperature(prefix_ids, max_new_tokens, usage, temperature)
        finally:
            for key in fields:
                self.sampling_compute[key] = self.sampling_compute.get(key, 0) + getattr(usage, key) - before[key]


class ExperienceSamplingAblation(DiagnosticExperiencePower):
    LLM_CLASS = SamplingComputeLLM
    def __init__(self, *args, sampling_arm, **kwargs):
        self.sampling_arm = sampling_arm
        use_guide, beta = ARMS[sampling_arm]
        kwargs.update(diagnostic_arm='mh', fixed_alpha=1.5,
                      experience_beta=beta, experience_use_guide=use_guide,
                      proposal_temperature=1., incumbent_temperature=1.,
                      public_review_limit=0)
        super().__init__(*args, **kwargs)
        self._llm.sampling_compute = {}

    def version(self):
        return '2026.10.07-v79'

    def _sampling_target(self):
        return ('p_original^1.0 * p_frozen_training_memory^0.5'
                if self.sampling_arm == 'tilted' else 'p_original^1.5')

    def _state_cut_probability(self, state, cut, cuts):
        return 1./len(cuts) if cut in cuts else 0.

    def _draw_state_cut(self, state, cuts):
        cut = self._rng.choice(cuts)
        return cut, self._state_cut_probability(state, cut, cuts)

    def _event(self, event, **values):
        if event == 'cost_aware_sampler_configuration':
            return  # This ablation bypasses the inherited cost-aware cut law.
        return super()._event(event, **values)

    async def run(self, instruction, environment, context):
        self._event('experience_sampling_ablation_configuration',
            sampling_arm=self.sampling_arm, alpha=self._fixed_alpha,
            beta=self._experience_beta, experience_use_guide=self._experience_use_guide,
            target=self._sampling_target(), proposal_context=(
                'frozen_training_experience' if self._experience_use_guide else 'original'),
            cut_law='uniform_over_restorable_policy_tokens',
            proposal_correction='actual_T1_proposal_logprobs_and_reverse_cut_probability',
            verifier_used_online=False)
        try:
            return await super().run(instruction, environment, context)
        finally:
            self._event('experience_sampling_compute_summary', sampling_arm=self.sampling_arm,
                        **self._llm.sampling_compute)
            details = (context.metadata or {}).get('cumulative_mcmc_power', {})
            for key in ('cut_parameters', 'nominal_cut_masses', 'boundary_thinning', 'public_failure_signal'):
                details.pop(key, None)
            details.update(experiment_arm='v79_experience_sampling_ablation',
                sampling_arm=self.sampling_arm, experience_use_guide=self._experience_use_guide,
                experience_beta=self._experience_beta, target=self._sampling_target(),
                cut_distribution='uniform_over_restorable_policy_tokens',
                proposal_correction='actual_T1_context_policy_and_reverse_cut_probability',
                sampling_compute=dict(self._llm.sampling_compute),
                finite_budget_conditional_agent_sampler=True, exact_global_sample_claim=False)
