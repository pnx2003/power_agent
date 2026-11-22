from power_agent.claw_recovery_round386 import ClawController, register


def controller(name):
    recipes = {}
    register(recipes)
    c = ClawController('typed_adaptive_stall')
    c.recipe = recipes[name]
    return c


def test_confirmed_failure_can_reduce_exploration_in_both_phases():
    c = controller('claw_focus386')
    c.observe(True, ['a'], 'failed')
    assert not c.remaining
    c.observe(True, ['b'], 'failed2')
    assert c.parameters(True)[0]['temperature'] == .85
    assert c.parameters(False)[0]['temperature'] == .8
    assert c.parameters(False)[0]['presence_penalty'] == 0.
    c.observe(True, ['c'], 'failed3')
    assert not c.remaining


def test_temperature_only_recovery_never_raises_presence():
    c = controller('claw_temperature386')
    c.observe(True, ['a'], 'failed')
    c.observe(True, ['b'], 'failed2')
    assert c.parameters(True)[0]['temperature'] == 1.1
    assert c.parameters(True)[0]['presence_penalty'] == .5
    assert c.parameters(False)[0]['temperature'] == 1.


def test_loop_only_ignores_single_errors_and_progressing_retries():
    c = controller('claw_loop_escape386')
    for i in range(5):
        c.observe(True, ['{"name":"Bash"}'], f'new failure detail{i}')
    assert not c.remaining
    for _ in range(3):
        c.observe(False, ['{"name":"Bash"}'], 'unchanged')
    assert c.remaining
    assert c.parameters(True)[0]['temperature'] == 1.15


def test_alternating_cycle_uses_recent_evidence_and_excludes_read_only():
    c = controller('claw_loop_focus386')
    for _ in range(5):
        c.observe(False, ['{"name":"Read"}'], 'same contents')
    assert not c.remaining
    for command, output in [('a', 'one'), ('b', 'two'), ('a', 'one'), ('b', 'two')]:
        c.observe(False, [command], output)
    assert c.remaining
    assert c.parameters(True)[0]['temperature'] == .85
    c.observe(False, ['new'], 'new useful evidence')
    assert not c.remaining


def test_precision_only_never_heats_runtime_errors():
    c = controller('claw_precision386')
    for _ in range(3):
        c.observe(True, ['x'], 'generic runtime failure')
    assert not c.remaining
    c.observe(True, ['python'], 'SyntaxError: broken')
    assert c.parameters(True)[0]['temperature'] == 1.
    assert c.parameters(False)[0]['temperature'] == .7
