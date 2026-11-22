"""Retain all incumbent TB sampling values and change only recovery gates/window."""
from dataclasses import replace
from power_agent.selective_feedback_round615 import controller_class
from power_agent.tb21_transfer_entry_round601 import ProgressSamplingAgent


class FeedbackGateAgent(ProgressSamplingAgent):
    def __init__(self,*args,registered_policy_overrides=None,**kwargs):
        config=dict(registered_policy_overrides or {})
        window=config.pop('gate_window616')
        mode=config.pop('component616','main')
        super().__init__(*args,registered_policy_overrides={},**kwargs)
        original=self._llm.progress_controller
        controller=controller_class(type(original),dict(error_streak=2,loop_repeats=2))(original.name)
        controller.recipe=replace(original.recipe,window=window,errors=mode!='no_error',loops=mode!='no_loop',adaptive=mode!='constant_intensity')
        if mode in ('temperature_only','presence_only'):
            parent=controller.parameters
            def parameters(thinking):
                params,phase=parent(thinking)
                recipe=controller.recipe
                if mode=='temperature_only':
                    params['presence_penalty']=recipe.thought_presence if thinking else recipe.action_presence
                else:
                    params['temperature']=recipe.thought_temperature if thinking else recipe.action_temperature
                return params,phase
            controller.parameters=parameters
        self._llm.progress_controller=controller
