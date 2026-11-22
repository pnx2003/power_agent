"""GLM adaptation of the original fixed base; no recovery or extra sampling."""
from power_agent.tb21_glm_progress_round393 import GLMProgressAgent
from power_agent.progress_sampling_round355 import Recipe


class GLMBaseAgent(GLMProgressAgent):
    def __init__(self,*args,registered_policy=None,**kwargs):
        super().__init__(*args,registered_policy='typed_adaptive_stall',**kwargs)
        self.progress_recipe='fixed_base'
        self._llm.registered_policy_name='fixed_base'
        controller=self._llm.progress_controller
        controller.name='fixed_base'
        controller.recipe=Recipe(errors=False,loops=False,adaptive=False,
            always_split=False,action_mode='hot',thought_temperature=.6,
            thought_presence=0.,action_temperature=.6,action_presence=0.)

