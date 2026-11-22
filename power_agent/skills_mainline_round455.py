"""Bounded thought-only recovery; preserve the registered public triggers."""
from dataclasses import replace
from power_agent.main_experiment_components_round404 import install as components

POLICIES=('skills_mainline_weak455','skills_mainline_mild455','skills_mainline_presencefree455','skills_mainline_cool455')
SETTINGS={POLICIES[0]:(.6,.10,.10),POLICIES[1]:(.6,.20,.20),
          POLICIES[2]:(.6,.20,0.),POLICIES[3]:(.4,.20,.10)}


def install(module):
    if getattr(module,'_skills_mainline455',False):return
    components(module)
    for name,(anchor,temperature_gain,presence_gain) in SETTINGS.items():
        module.RECIPES[name]=replace(module.RECIPES['main_skills404'],
            thought_temperature=anchor,action_temperature=anchor,thought_presence=0.,action_presence=0.,
            component_ablation=name)
    parent=module.ProgressController
    class MainlineController(parent):
        def parameters(self,thinking):
            mode=getattr(self.recipe,'component_ablation','')
            if mode not in SETTINGS:return super().parameters(thinking)
            anchor,tgain,pgain=SETTINGS[mode]
            parameters=dict(temperature=anchor,presence_penalty=0.,top_p=.95,top_k=20)
            if self.remaining and thinking:
                return dict(parameters,temperature=anchor+tgain*self.pressure,
                    presence_penalty=pgain*self.pressure),'recovery_thought'
            return parameters,'recovery_action_base' if self.remaining else 'fixed_explore'
    module.ProgressController=MainlineController
    module._skills_mainline455=True
