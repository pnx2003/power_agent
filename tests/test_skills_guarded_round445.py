import types
from pathlib import Path

from power_agent.skills_guarded_recovery_round445 import install


def controller(policy):
    # A fresh copy avoids changing the controller used by other tests.
    module = types.ModuleType('sampling_test445')
    exec(Path('power_agent/progress_sampling_round355.py').read_text(), module.__dict__)
    install(module)
    result = module.ProgressController('typed_adaptive_stall')
    result.recipe = module.RECIPES[policy]
    return result


def test_runtime_error_repairs_instead_of_heating_and_clean_turn_resets():
    c = controller('skills_guarded445')
    c.observe(True, ['command'], 'Error: failed')
    assert c.parameters(True)[0]['temperature'] == .4
    assert c.parameters(False)[0]['temperature'] == .2
    c.observe(False, ['different'], 'ok')
    assert c.parameters(True)[0]['temperature'] == .6


def test_only_three_consecutive_identical_actions_trigger_loop_escape():
    c = controller('skills_loop_only445')
    c.observe(False, ['read'], 'same')
    c.observe(False, ['other'], 'different')
    c.observe(False, ['read'], 'same')
    assert not c.remaining
    c.observe(False, ['read'], 'same')
    assert not c.remaining
    c.observe(False, ['read'], 'same')
    assert c.remaining and c.active_kind == 'loop'
    assert .6 < c.parameters(True)[0]['temperature'] <= .8
