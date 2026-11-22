"""Training-trajectory context with the original cost-aware token MH kernel."""

from power_agent.reference_conditioned_token_power import ReferenceConditionedTokenPower
from power_agent.training_trajectory_memory import TrainingTrajectoryContext


class TrainingReferenceTokenPower(ReferenceConditionedTokenPower):
    REFERENCE_CONTEXT_CLASS = TrainingTrajectoryContext

    @classmethod
    def name(cls):
        return 'training-reference-token-power-mh'

    def version(self):
        return '2026.10.05.2-training-prototype'

    async def run(self, instruction, environment, context):
        try:
            return await super().run(instruction, environment, context)
        finally:
            details = (context.metadata or {}).get('cumulative_mcmc_power', {})
            details.update(experiment_arm='v76_training_reference_token_mh_prototype',
                           reference_scope='independent_terminal_training_tasks')
