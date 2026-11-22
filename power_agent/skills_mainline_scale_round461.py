"""Typed public-feedback recovery, with stable actions and adaptive thought search."""
from dataclasses import replace
import json
import re

ANCHORS={'split':(.6,.4),'steady':(.6,.6),'anchor':(.8,.8)}
ENVELOPES={'cautious':(.25,.2,1),'balanced':(.45,.4,2),'persistent':(.6,.5,3)}
CONFIGS={}
for anchor,(thought,action) in ANCHORS.items():
    for envelope,(delta,presence,window) in ENVELOPES.items():
        for repeats in [2,3]:
            CONFIGS[f'skills_typed_{anchor}_{envelope}_r{repeats}461']=dict(thought=thought,action=action,
                delta=delta,presence=presence,window=window,repeats=repeats,errors=True,loops=True,adaptive=True,temperature=True,presence_channel=True)
STATIC={f'skills_static_{anchor}461':(thought,action) for anchor,(thought,action) in ANCHORS.items()}


def add_ablations(name):
    for mode in ['no_error','no_loop','no_adaptive','temperature_only','presence_only']:
        config=dict(CONFIGS[name])
        if mode=='no_error':config['errors']=False
        elif mode=='no_loop':config['loops']=False
        elif mode=='no_adaptive':config['adaptive']=False
        elif mode=='temperature_only':config['presence_channel']=False
        elif mode=='presence_only':config['temperature']=False
        CONFIGS[name+'_'+mode]=config


def install(module):
    if getattr(module,'_skills461',False):return
    from power_agent.skills_recovery_round458 import install as previous
    previous(module)
    for name,c in CONFIGS.items():
        module.RECIPES[name]=replace(module.RECIPES['main_skills404'],component_ablation=name,
            thought_temperature=c['thought'],action_temperature=c['action'],thought_presence=0.,action_presence=0.,
            errors=c['errors'],loops=c['loops'],adaptive=c['adaptive'],window=c['window'],always_split=True)
    for name,(thought,action) in STATIC.items():
        module.RECIPES[name]=replace(module.RECIPES['main_skills404'],component_ablation=name,errors=False,loops=False,
            adaptive=False,thought_temperature=thought,action_temperature=action,thought_presence=0.,action_presence=0.,always_split=True)
    parent=module.ProgressController
    class Controller(parent):
        def observe(self,public_error,commands,output,public_delta=None):
            name=self.recipe.component_ablation
            if name not in CONFIGS and name not in STATIC:return super().observe(public_error,commands,output,public_delta)
            c=CONFIGS.get(name);names=[]
            for command in commands:
                try:names.append(json.loads(command).get('name','').lower())
                except (ValueError,AttributeError):pass
            readonly=bool(names) and all(n in ['read','grep','glob','read_file','list_dir'] for n in names)
            explicit=bool(re.search(r'^(?:Error:|<tool_use_error>|File does not exist\.|Permission denied)',output,re.M))
            visible=output if not readonly or explicit else ''
            kind=module.failure_kind(visible,bool(public_error) and (not readonly or explicit))
            normalized=re.sub(r'(?m)^(?:Wall time:|Duration:|Process exited with code 0).*$','',output).strip()
            signature=(tuple(commands),normalized)
            self._repeats461=getattr(self,'_repeats461',0)+1 if signature==getattr(self,'_signature461',None) else 1
            self._signature461=signature
            loop=bool(c and c['loops'] and commands and self._repeats461>=c['repeats'])
            error=bool(c and c['errors'] and kind)
            trigger=loop or error
            self.turns+=1
            self.remaining=c['window'] if trigger else max(0,self.remaining-1)
            if trigger:self.active_kind='loop' if loop else kind
            elif not self.remaining:self.active_kind=None
            self.pressure=min(1.,self.pressure+.35) if trigger else self.pressure*.5
            self.last=dict(public_error=bool(kind),detected_error_kind=kind,active_error_kind=self.active_kind,
                repeated_action_output=loop,occurrences=self._repeats461,active=self.remaining>0,
                pressure=self.pressure,remaining=self.remaining,public_turn=self.turns,verifier_feedback_used=False)
            return dict(self.last)

        def parameters(self,thinking):
            name=self.recipe.component_ablation
            if name not in CONFIGS and name not in STATIC:return super().parameters(thinking)
            c=CONFIGS.get(name);thought,action=(c['thought'],c['action']) if c else STATIC[name]
            params=dict(temperature=thought if thinking else action,presence_penalty=0.,top_p=.95,top_k=20)
            if not c or not self.remaining:return params,'stable_anchor461'
            strength=(.4+.6*self.pressure) if c['adaptive'] else 1.
            if self.active_kind=='precision':
                if not thinking and c['temperature']:params['temperature']=min(action,.3)
                return params,'precision_thought461' if thinking else 'precision_action461'
            # A failed assertion or stalled action needs another line of thought;
            # keep the action channel stable while broadening thought sampling.
            if thinking:
                if c['temperature']:params['temperature']=thought+(min(1.25,thought+c['delta'])-thought)*strength
                if c['presence_channel']:params['presence_penalty']=c['presence']*strength
            return params,'explore_thought461' if thinking else 'stable_action461'
    module.ProgressController=Controller
    module._skills461=True
