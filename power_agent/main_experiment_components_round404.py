"""Single-component ablations of the frozen, benchmark-specific main method.

Registration starts from round375 recipes. A sampling-channel ablation changes
only its dynamic channel; public triggers, recovery length, other parameters,
tools, prompts and evaluation budgets are retained.
"""
from dataclasses import dataclass,replace

BENCHMARKS=('tb','skills','claw')
MODES=('no_loop','temperature_only','presence_only','no_adaptive','no_error_trigger')
POLICIES=tuple(f'main_{bench}404' for bench in BENCHMARKS)+tuple(
    f'ablate_{bench}_{mode}404' for bench in BENCHMARKS for mode in MODES)


def install(module):
    if getattr(module,'_main_components404_installed',False):return
    original_recipe=module.Recipe
    original_controller=module.ProgressController

    @dataclass(frozen=True)
    class ComponentRecipe(original_recipe):
        component_ablation: str = ''

    for bench in BENCHMARKS:
        source=module.RECIPES['typed_adaptive_stall' if bench=='tb' else 'ablate_error_types']
        values={k:getattr(source,k) for k in original_recipe.__dataclass_fields__}
        primary=ComponentRecipe(**values)
        module.RECIPES[f'main_{bench}404']=primary
        for mode in MODES:
            overrides=dict(component_ablation=mode)
            if mode=='no_loop':overrides['loops']=False
            if mode=='no_adaptive':overrides['adaptive']=False
            if mode=='no_error_trigger':overrides['errors']=False
            module.RECIPES[f'ablate_{bench}_{mode}404']=replace(primary,**overrides)

    class ComponentController(original_controller):
        def parameters(self,thinking):
            parameters,phase=super().parameters(thinking)
            mode=getattr(self.recipe,'component_ablation','')
            if mode=='temperature_only':
                parameters=dict(parameters,presence_penalty=(self.recipe.thought_presence if thinking
                                                             else self.recipe.action_presence))
            elif mode=='presence_only':
                parameters=dict(parameters,temperature=(self.recipe.thought_temperature if thinking
                                                       else self.recipe.action_temperature))
            return parameters,phase

    module.Recipe=ComponentRecipe
    module.ProgressController=ComponentController
    module._main_components404_installed=True
