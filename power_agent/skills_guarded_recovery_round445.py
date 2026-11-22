"""Precision repair for errors; exploration only after consecutive stalls."""
from dataclasses import replace
from power_agent.skills_adaptation_round428 import install as adaptation, MAIN

POLICIES = ('skills_guarded445', 'skills_precision445',
            'skills_cool_guarded445', 'skills_loop_only445')


def install(module):
    if getattr(module, '_guarded445', False):
        return
    adaptation(module)
    for policy in POLICIES:
        module.RECIPES[policy] = replace(module.RECIPES[MAIN], component_ablation=policy,
            window=1, always_split=policy == 'skills_precision445',
            thought_temperature=.4 if policy == 'skills_cool_guarded445' else .6,
            errors=policy != 'skills_loop_only445')
    parent = module.ProgressController

    class GuardedController(parent):
        def observe(self, public_error, commands, output, public_delta=None):
            if self.recipe.component_ablation not in POLICIES:
                return super().observe(public_error, commands, output, public_delta)
            signature = (tuple(commands), output)
            self._repeat445 = getattr(self, '_repeat445', 0) + 1 if signature == getattr(self, '_signature445', None) else 1
            self._signature445 = signature
            state = super().observe(public_error, [], output, public_delta)
            repeated = bool(commands) and self._repeat445 >= 3
            if repeated:
                self.remaining = 1
                self.active_kind = 'loop'
                self.pressure = min(1., self.pressure + .25)
            self.last.update(repeated_action_output=repeated, occurrences=self._repeat445,
                active=self.remaining > 0, remaining=self.remaining, pressure=self.pressure,
                active_error_kind=self.active_kind)
            return dict(self.last)

        def parameters(self, thinking):
            mode = self.recipe.component_ablation
            if mode not in POLICIES:
                return super().parameters(thinking)
            anchor = self.recipe.thought_temperature
            action = .2 if mode == 'skills_precision445' else .6
            params = dict(temperature=anchor if thinking else action,
                          presence_penalty=0., top_p=.95, top_k=20)
            if not self.remaining:
                return params, 'guarded445_anchor'
            if self.active_kind == 'loop':
                return dict(params, temperature=min(.8, anchor + .2 * self.pressure) if thinking else .4,
                            presence_penalty=.1 * self.pressure if thinking else 0.), 'guarded445_loop'
            return dict(params, temperature=min(anchor, .4) if thinking else .2), 'guarded445_repair'

    module.ProgressController = GuardedController
    module._guarded445 = True
