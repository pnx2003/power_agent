from power_agent.skills_recovery_round385 import SkillsController, register


def controller(name):
    recipes = {}
    register(recipes)
    c = SkillsController('typed_adaptive_stall')
    c.recipe = recipes[name]
    return c


def test_successful_repeated_tools_are_not_stalls():
    c = controller('skills_confirm385')
    for _ in range(5):
        c.observe(False, ['Read same-file'], 'contents')
    assert not c.remaining


def test_runtime_failures_require_confirmation_and_one_pulse():
    c = controller('skills_confirm385')
    c.observe(True, ['a'], 'Exit code 1')
    assert not c.remaining
    c.observe(True, ['b'], 'Exit code 1')
    assert c.parameters(True)[0]['temperature'] == 1.08
    assert c.parameters(False)[0]['temperature'] == 1.
    c.observe(True, ['c'], 'Exit code 1')
    assert not c.remaining
    c.observe(False, ['good'], 'ok')
    assert c.failure_streak == 0


def test_precision_error_only_changes_execution():
    c = controller('skills_precision385')
    c.observe(True, ['python broken.py'], 'SyntaxError: broken')
    assert c.parameters(True)[0]['temperature'] == 1.
    assert c.parameters(False)[0]['temperature'] == .8
    assert c.parameters(False)[0]['presence_penalty'] == 0.
    c.observe(False, ['python fixed.py'], 'ok')
    assert c.parameters(False)[0]['presence_penalty'] == .5


def test_execution_variant_keeps_thinking_fixed():
    c = controller('skills_execution385')
    c.observe(True, ['a'], 'failed')
    c.observe(True, ['b'], 'failed')
    assert c.parameters(True)[0]['temperature'] == 1.
    assert c.parameters(True)[0]['presence_penalty'] == .5
    assert c.parameters(False)[0]['temperature'] == .9
    assert c.parameters(False)[0]['presence_penalty'] == 0.
