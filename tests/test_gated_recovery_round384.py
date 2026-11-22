from power_agent.gated_recovery_round384 import GatedController, register


def controller(name):
    recipes = {}
    register(recipes)
    result = GatedController('typed_adaptive_stall')
    result.recipe = recipes[name]
    return result


def test_two_failures_gate_one_pulse_and_success_resets():
    c = controller('confirm_mild384')
    c.observe(True, ['bad1'], 'failed1')
    assert not c.remaining
    c.observe(True, ['bad2'], 'failed2')
    assert c.parameters(True)[0]['temperature'] == 1.1
    c.observe(True, ['bad3'], 'failed3')
    assert not c.remaining
    c.observe(False, ['good'], 'ok')
    c.observe(True, ['bad4'], 'failed4')
    assert not c.remaining
    c.observe(True, ['bad5'], 'failed5')
    assert c.remaining == 1


def test_repeated_successful_reads_do_not_trigger_and_cycles_must_be_consecutive():
    c = controller('confirm_mild384')
    for _ in range(4):
        c.observe(False, ['{"name":"Read","arguments":"x"}'], 'contents')
    assert not c.remaining
    for _ in range(3):
        c.observe(False, ['{"name":"Edit","arguments":"x"}'], 'unchanged')
    assert c.remaining == 1
    c.observe(False, ['other'], 'different')
    c.observe(False, ['{"name":"Edit","arguments":"x"}'], 'unchanged')
    assert not c.remaining


def test_action_release_only_changes_action_after_confirmation():
    c = controller('action_release384')
    assert c.parameters(False)[0]['presence_penalty'] == .5
    c.observe(True, ['bad1'], 'bad1')
    c.observe(True, ['bad2'], 'bad2')
    assert c.parameters(False)[0]['presence_penalty'] == 0.
    assert c.parameters(True)[0]['presence_penalty'] == .5
    c.observe(False, ['good'], 'new output')
    assert c.parameters(False)[0]['presence_penalty'] == .5


def test_single_error_recovery_is_mild_and_clears_on_clean_cycle():
    c = controller('single_mild384')
    c.observe(True, ['bad'], 'error')
    assert c.parameters(True)[0]['temperature'] == 1.05
    c.observe(False, ['good'], 'new output')
    assert not c.remaining
    assert c.parameters(True)[0]['presence_penalty'] == .5


def test_cool_anchor_and_legacy_behavior_remain_distinct():
    c = controller('cool_confirm384')
    assert c.parameters(True)[0]['temperature'] == .8
    c.observe(True, ['a'], 'failed')
    c.observe(True, ['b'], 'failed again')
    assert c.parameters(True)[0]['temperature'] == 1.
    assert c.parameters(False)[0]['temperature'] == .8
    old = GatedController('typed_adaptive_stall')
    old.observe(True, ['a'], 'SyntaxError: broken')
    assert old.parameters(False)[1] == 'repair_action_precision'
