"""Explicit decoder contrasts and a mild candidate retaining the original anchor."""
from dataclasses import replace
from power_agent.tb21_transfer_entry_round601 import ProgressSamplingAgent as Parent


class MatchedBaseAgent(Parent):
    def __init__(self,*args,registered_policy_overrides=None,**kwargs):
        config=dict(registered_policy_overrides or {})
        variant=config.pop('matched_variant622','anchor_only')
        super().__init__(*args,registered_policy_overrides=None,**kwargs)
        previous=self._llm.progress_controller
        class Controller(type(previous)):
            def parameters(self,thinking):
                warm=variant=='warm_mild'
                nominal=dict(temperature=1. if warm else .6,presence_penalty=.5 if warm else 0.,top_p=.95,top_k=20)
                if warm:
                    if not self.remaining:return nominal,'warm_nominal622'
                    if self.active_kind=='precision':
                        return (nominal,'warm_precision_thought622') if thinking else (dict(nominal,temperature=.8,presence_penalty=.25),'warm_precision_action622')
                    if not thinking:return nominal,'warm_action622'
                    strength=self.pressure if self.recipe.adaptive else 1.
                    return dict(nominal,temperature=1.+.15*strength,presence_penalty=.5+.25*strength),'warm_recovery622'
                if variant=='anchor_only':
                    params,phase=super().parameters(thinking)
                    if phase in ['fixed_explore','repair_thought_base','recovery_action_base']:
                        params=nominal
                    return params,phase
                if not self.remaining:return nominal,'matched_base622'
                if self.active_kind=='precision':
                    return (nominal,'matched_precision_thought622') if thinking else (dict(nominal,temperature=.4),'matched_precision_action622')
                if not thinking:return nominal,'matched_action622'
                strength=self.pressure if self.recipe.adaptive else 1.
                return dict(nominal,temperature=.6+.35*strength,presence_penalty=.25*strength),'matched_recovery622'
        controller=Controller(previous.name)
        controller.recipe=previous.recipe if variant=='warm_mild' else replace(previous.recipe,
            thought_temperature=.6,action_temperature=.6,thought_presence=0.,action_presence=0.)
        if variant=='warm_mild':controller.recipe=replace(controller.recipe,window=1)
        if variant=='matched_mild':
            controller.recipe=replace(controller.recipe,precision_temperature=.4,precision_presence=0.)
        self._llm.progress_controller=controller
        self.matched_variant622=variant

    async def run(self,instruction,environment,context):
        try:return await super().run(instruction,environment,context)
        finally:
            context.metadata['matched_base622']=dict(variant=self.matched_variant622,
                nominal_temperature=1. if self.matched_variant622=='warm_mild' else .6,
                nominal_presence=.5 if self.matched_variant622=='warm_mild' else 0.,public_feedback_only=True,
                original_scoring=True,prompts_changed=False,budgets_changed=False)
