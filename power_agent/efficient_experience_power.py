"""Low-overhead guide controls and bounded cost-aware experience MH."""

from power_agent.diagnostic_experience_power import DiagnosticExperiencePower
from power_agent.experience_sampling_ablation import SamplingComputeLLM


class EfficientExperiencePower(DiagnosticExperiencePower):
    LLM_CLASS = SamplingComputeLLM

    def __init__(self, *args, diagnostic_arm='mh', **kwargs):
        if diagnostic_arm not in ('base', 'guide', 'mh'):
            raise ValueError('efficiency pilot supports base, guide and mh')
        alpha, beta = (1.5, .5) if diagnostic_arm == 'mh' else (1., 1.)
        kwargs.update(fixed_alpha=alpha, experience_beta=beta,
                      proposal_temperature=1., incumbent_temperature=1.,
                      public_review_limit=0, exact_stop_search_on_terminal=True)
        super().__init__(*args, diagnostic_arm=diagnostic_arm, **kwargs)
        self._llm.sampling_compute = {}

    def version(self):
        return '2026.10.08-v80'

    def _sampling_target(self):
        if self.diagnostic_arm == 'mh':
            return 'p_original^1.0 * p_frozen_training_memory^0.5'
        return 'single_original_policy' if self.diagnostic_arm == 'base' else 'single_memory_policy'

    async def run(self, instruction, environment, context):
        self._event('efficiency_configuration', arm=self.diagnostic_arm,
                    mcmc_steps=self._mcmc_steps, block_size=self._block_size,
                    cut_law='cost_aware_with_reverse_probability' if self._mcmc_steps else 'unused',
                    terminal_policy='preserve_live_incumbent',
                    score_original_context=self.diagnostic_arm == 'mh',
                    hidden_verifier_used_online=False, exact_global_sample_claim=False)
        try:
            return await super().run(instruction, environment, context)
        finally:
            self._event('experience_sampling_compute_summary', arm=self.diagnostic_arm,
                        **self._llm.sampling_compute)
            context.metadata['v80_efficiency'] = dict(
                arm=self.diagnostic_arm, target=self._sampling_target(),
                sampling_compute=dict(self._llm.sampling_compute),
                adaptive_terminal_stopping=True, exact_global_sample_claim=False)
