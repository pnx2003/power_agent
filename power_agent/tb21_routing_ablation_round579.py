"""Single routing changes to the Terminal-Bench reference FCD controller."""
from dataclasses import replace
from power_agent import progress_sampling_round355 as sampling
from power_agent.main_experiment_components_round404 import install
install(sampling)
from power_agent.tb21_progress_sampling_round355 import ProgressSamplingAgent


class RoutingAblationAgent(ProgressSamplingAgent):
    def __init__(self, *args, registered_policy='main_tb404', routing_ablation579, **kwargs):
        super().__init__(*args, registered_policy='main_tb404', **kwargs)
        controller = self._llm.progress_controller
        if routing_ablation579 == 'shared_phase_parameters':
            original = controller.parameters
            controller.parameters = lambda thinking: original(True)
        elif routing_ablation579 == 'untyped_error_recovery':
            controller.recipe = replace(controller.recipe, feedback_mode='expanded')
        else:
            raise ValueError(routing_ablation579)
        self._llm.routing_ablation579 = routing_ablation579
