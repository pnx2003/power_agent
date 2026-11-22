from dataclasses import asdict
from types import SimpleNamespace

from power_agent.progress_sampling_round355 import Recipe,ProgressController
from power_agent.skills_anchor_profiles_round414 import install,ANCHORS


def test_anchor_variants_preserve_every_recovery_component():
    original=Recipe(feedback_mode='expanded',loops=True,window=2,action_mode='base',adaptive=True)
    module=SimpleNamespace(RECIPES={'ablate_error_types':original})
    install(module)
    changed={'thought_temperature','action_temperature','thought_presence','action_presence'}
    for policy,(temperature,presence) in ANCHORS.items():
        value=module.RECIPES[policy]
        assert {k:v for k,v in asdict(value).items() if k not in changed}=={
            k:v for k,v in asdict(original).items() if k not in changed}
        c=ProgressController('ablate_error_types');c.recipe=value
        assert c.parameters(True)[0]['temperature']==temperature
        assert c.parameters(False)[0]['presence_penalty']==presence
        c.observe(True,['python solve.py'],'Exit code 1')
        assert c.remaining==2
        assert c.parameters(True)[0]['temperature']==1.0875
        assert c.parameters(True)[0]['presence_penalty']==0.7625
        assert c.parameters(False)[0]['temperature']==temperature
    assert module.RECIPES['ablate_error_types']==original
