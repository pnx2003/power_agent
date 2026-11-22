"""Matched full-benchmark controls for the development-selected Skills recipe."""
from dataclasses import replace
from power_agent.main_experiment_components_round404 import install as components

MODES = ('static_anchor', 'no_error_trigger', 'no_loop', 'no_adaptive',
         'temperature_only', 'presence_only')
MAIN = 'skills_adapt_main428'
POLICIES = (MAIN, 'fixed_base', 'fixed_explore') + tuple('skills_adapt_' + mode + '428' for mode in MODES)


def install(module):
    components(module)
    anchor = replace(module.RECIPES['main_skills404'], thought_temperature=.6,
                     action_temperature=.6, thought_presence=0., action_presence=0.)
    module.RECIPES[MAIN] = anchor
    for mode in MODES:
        changes = dict(component_ablation=mode)
        if mode == 'static_anchor':
            changes.update(errors=False, loops=False, adaptive=False)
        elif mode == 'no_error_trigger':
            changes['errors'] = False
        elif mode == 'no_loop':
            changes['loops'] = False
        elif mode == 'no_adaptive':
            changes['adaptive'] = False
        module.RECIPES['skills_adapt_' + mode + '428'] = replace(anchor, **changes)
