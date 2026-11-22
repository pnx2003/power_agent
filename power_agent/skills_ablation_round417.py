"""Single-factor diagnostics of the preregistered T.8/p0 Skills candidate."""
from dataclasses import replace
from power_agent.main_experiment_components_round404 import install as components
MODES=('static_anchor','no_error_trigger','no_loop','no_adaptive','temperature_only','presence_only')


def install(module):
    components(module)
    anchor=replace(module.RECIPES['main_skills404'],thought_temperature=.8,
        action_temperature=.8,thought_presence=0.,action_presence=0.)
    for mode in MODES:
        changes={'component_ablation':mode}
        if mode=='static_anchor':changes.update(errors=False,loops=False,adaptive=False)
        elif mode=='no_error_trigger':changes['errors']=False
        elif mode=='no_loop':changes['loops']=False
        elif mode=='no_adaptive':changes['adaptive']=False
        module.RECIPES['skills_anchor_'+mode+'417']=replace(anchor,**changes)
