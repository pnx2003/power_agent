"""Token MH with a configurable proposal temperature and a fixed power target."""

from power_agent.factorial_artifact_mcmc_power import ExactTokenTrajectoryPowerMCMC


class TemperatureTokenPower(ExactTokenTrajectoryPowerMCMC):
    def __init__(self, *args, **kwargs):
        # MH uses the actual q_T logprobs. T=1/alpha is an efficient proposal
        # choice from the paper, rather than a requirement of MH correctness.
        kwargs['require_inverse_temperature'] = False
        super().__init__(*args, **kwargs)

    @classmethod
    def name(cls):
        return 'temperature-ablation-token-power-mh'

    def version(self):
        return '2026.10.02.1'

    async def run(self, instruction, environment, context):
        try:
            await super().run(instruction, environment, context)
        finally:
            details = (context.metadata or {}).get('cumulative_mcmc_power', {})
            details.update(experiment_arm='v70_fixed_target_temperature_ablation',
                           fixed_target_alpha=self._fixed_alpha,
                           proposal_temperature=self._proposal_temperature,
                           incumbent_temperature=self._incumbent_temperature,
                           mh_proposal_correction='actual_q_T_logprob',
                           temperature_does_not_change_power_target=True)
