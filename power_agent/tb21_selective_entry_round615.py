"""Selective public-feedback policy on the existing official terminal agent."""
from dataclasses import replace
from power_agent.selective_feedback_round615 import controller_class
from power_agent import tb21_progress_sampling_round355 as implementation


class SelectiveTerminalAgent(implementation.ProgressSamplingAgent):
    def __init__(self, *args, registered_policy_overrides=None, **kwargs):
        overrides = dict(registered_policy_overrides or {})
        config = overrides.pop('selective615')
        mode = overrides.pop('component615', 'main')
        super().__init__(*args, registered_policy_overrides={}, **kwargs)
        original = self._llm.progress_controller
        controller = controller_class(type(original), config)(original.name)
        overrides.update(thought_temperature=config['thought_anchor'],
                         action_temperature=config['action_anchor'],
                         thought_presence=0., action_presence=0.,
                         precision_temperature=config.get('precision',.4), precision_presence=0.)
        controller.recipe = replace(original.recipe, **overrides,
                                    errors=mode != 'no_error', loops=mode != 'no_loop',
                                    adaptive=mode != 'constant_intensity')
        if mode in ('temperature_only', 'presence_only'):
            parent = controller.parameters
            def parameters(thinking):
                value, phase = parent(thinking)
                if mode == 'temperature_only':
                    value['presence_penalty'] = 0.
                else:
                    value['temperature'] = config['thought_anchor'] if thinking else config['action_anchor']
                return value, phase
            controller.parameters = parameters
        self._llm.progress_controller = controller
