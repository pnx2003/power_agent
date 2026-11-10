from test_qwen36_skills_anchor_round551 import adapter, history


def configured():
    a = adapter()
    a.config.update(thought_anchor=1., thought_presence_anchor=1.5,
                    action_presence_anchor=0., presence_ceiling=2.)
    return a


def test_separate_nominal_phase_anchors():
    p = configured().plan([dict(role='user', content='test task')])
    assert p['thought_parameters']['temperature'] == 1.
    assert p['thought_parameters']['presence_penalty'] == 1.5
    assert p['action_parameters']['temperature'] == .6
    assert p['action_parameters']['presence_penalty'] == 0.
    assert p['split'] and not p['state']['active']


def test_recovery_adds_to_anchor_and_restores_after_clean_cycles():
    a = configured()
    p = a.plan(history('Error: command failed with exit code 1', 'a'))
    assert p['thought_parameters']['temperature'] > 1.
    assert 1.5 < p['thought_parameters']['presence_penalty'] <= 2.
    assert p['action_parameters']['presence_penalty'] == 0.
    a.plan(history('successful result one', 'b'))
    p = a.plan(history('successful result two', 'c'))
    assert not p['state']['active']
    assert p['thought_parameters']['presence_penalty'] == 1.5


def test_precision_keeps_thought_anchor_and_cools_only_action():
    p = configured().plan(history('main.c:7: error: expected semicolon', 'a'))
    assert p['thought_parameters']['temperature'] == 1.
    assert p['thought_parameters']['presence_penalty'] == 1.5
    assert p['action_parameters']['temperature'] == .4


def test_matched_static_keeps_same_anchors_without_feedback_recovery():
    from dataclasses import replace
    fcd = configured()
    static = configured()
    static.controller.recipe = replace(static.controller.recipe, errors=False, loops=False, adaptive=False)
    nominal = [dict(role='user', content='test task')]
    assert fcd.plan(nominal)['thought_parameters'] == static.plan(nominal)['thought_parameters']
    h = history('Error: command failed with exit code 1', 'a')
    changed = fcd.plan(h)
    fixed = static.plan(h)
    assert changed['state']['active'] and not fixed['state']['active']
    assert fixed['thought_parameters']['temperature'] == 1.
    assert fixed['thought_parameters']['presence_penalty'] == 1.5
