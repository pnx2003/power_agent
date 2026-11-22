"""Development-only bounded recovery, with unchanged normal/action sampling."""
from dataclasses import replace
from power_agent.skills_adaptation_round428 import install as install_adaptation, MAIN

CANDIDATE = 'skills_mild_recovery435'


def install(module):
    if getattr(module, '_mild_recovery435_installed', False):
        return
    install_adaptation(module)
    module.RECIPES[CANDIDATE] = replace(module.RECIPES[MAIN],
        component_ablation='mild_strength435')
    parent = module.ProgressController

    class MildRecoveryController(parent):
        def parameters(self, thinking):
            parameters, phase = super().parameters(thinking)
            if (self.recipe.component_ablation == 'mild_strength435'
                    and phase == 'recovery_thought'):
                parameters = dict(parameters, temperature=.6 + .4 * self.pressure,
                                  presence_penalty=.5 * self.pressure)
            return parameters, phase

    module.ProgressController = MildRecoveryController
    module._mild_recovery435_installed = True
