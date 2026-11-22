"""Public failure/loop recovery with separate precision and exploration channels."""
from dataclasses import replace
import json
import re

SETTINGS={
    'skills_causal458':(.6,.4,.85,.15),
    'skills_cold458':(.4,.2,.6,.1),
    'skills_action458':(.6,.2,.9,.1),
    'skills_zero_presence458':(.6,.4,.85,0.),
}
STATIC={'skills_static458':(.6,.4),'skills_static_cold458':(.4,.2),'skills_static_action458':(.6,.2)}
POLICIES=tuple(SETTINGS)+tuple(STATIC)+('fixed_base','main_skills404')


def install(module):
    if getattr(module,'_skills458',False):return
    from power_agent.main_experiment_components_round404 import install as components
    components(module)
    for name,(thought,action,*_) in {**SETTINGS,**STATIC}.items():
        module.RECIPES[name]=replace(module.RECIPES['main_skills404'],component_ablation=name,
            thought_temperature=thought,action_temperature=action,thought_presence=0.,action_presence=0.,
            errors=name in SETTINGS,loops=name in SETTINGS,adaptive=name in SETTINGS,always_split=True)
    parent=module.ProgressController
    class Controller(parent):
        def observe(self,public_error,commands,output,public_delta=None):
            mode=self.recipe.component_ablation
            if mode not in SETTINGS and mode not in STATIC:return super().observe(public_error,commands,output,public_delta)
            names=[]
            for command in commands:
                try:names.append(json.loads(command).get('name',''))
                except (ValueError,AttributeError):pass
            # Read/Grep output can contain source-code error strings. Only an
            # explicit tool failure makes such a read a recovery trigger.
            readonly=bool(names) and all(n.lower() in ['read','grep','glob','read_file','list_dir'] for n in names)
            explicit=bool(re.search(r'^(?:Error:|<tool_use_error>|File does not exist\.|Permission denied)',output,re.M))
            public_error=bool(public_error) and (not readonly or explicit)
            visible=output if not readonly or explicit else ''
            normalized=re.sub(r'(?m)^(?:Wall time:|Duration:|Process exited with code 0).*$','',output).strip()
            signature=(tuple(commands),normalized)
            self._consecutive458=getattr(self,'_consecutive458',0)+1 if signature==getattr(self,'_signature458',None) else 1
            self._signature458=signature
            state=super().observe(public_error,[],visible,public_delta=visible)
            repeated=bool(commands) and self._consecutive458>=3 and self.recipe.loops
            if repeated:
                self.remaining=2;self.active_kind='loop';self.pressure=min(1.,self.pressure+.25)
            self.last.update(repeated_action_output=bool(repeated),occurrences=self._consecutive458,
                active=self.remaining>0,remaining=self.remaining,pressure=self.pressure,active_error_kind=self.active_kind)
            return dict(self.last)

        def parameters(self,thinking):
            mode=self.recipe.component_ablation
            if mode not in SETTINGS and mode not in STATIC:return super().parameters(thinking)
            thought,action=(SETTINGS.get(mode) or STATIC[mode])[:2]
            params=dict(temperature=thought if thinking else action,presence_penalty=0.,top_p=.95,top_k=20)
            if not self.remaining or mode in STATIC:return params,'anchor458'
            if self.active_kind=='loop':
                ceiling,presence=SETTINGS[mode][2:]
                return dict(params,temperature=thought+(ceiling-thought)*self.pressure if thinking else action,
                    presence_penalty=presence*self.pressure if thinking else 0.),'loop_thought458' if thinking else 'loop_action458'
            return dict(params,temperature=min(thought,.4) if thinking else min(action,.2)),'precision_thought458' if thinking else 'precision_action458'
    module.ProgressController=Controller
    module._skills458=True
