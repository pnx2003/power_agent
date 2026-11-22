"""Small, predeclared changes to the selected SkillsBench main method."""
from dataclasses import asdict, replace

MAIN = 'skills_main416'
CANDIDATES = {
    'local': 'skills_anchor080_zero416',
    '147': 'skills_anchor080_quarter416',
    '168': 'skills_anchor060_zero416',
    '189': 'skills_window_one416',
}


def install(module):
    main = module.RECIPES['ablate_error_types']
    module.RECIPES.update({
        MAIN: main,
        CANDIDATES['local']: replace(main, thought_temperature=.8, action_temperature=.8,
                                     thought_presence=0., action_presence=0.),
        CANDIDATES['147']: replace(main, thought_temperature=.8, action_temperature=.8,
                                   thought_presence=.25, action_presence=.25),
        CANDIDATES['168']: replace(main, thought_temperature=.6, action_temperature=.6,
                                   thought_presence=0., action_presence=0.),
        CANDIDATES['189']: replace(main, window=1),
    })
    for role, candidate in CANDIDATES.items():
        module.RECIPES[f'skills_secondary_{role}416'] = replace(
            module.RECIPES[candidate], window=1 if role != '189' else 3)
    return {name: asdict(recipe) for name, recipe in module.RECIPES.items()
            if name.endswith('416')}
