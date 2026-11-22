from scripts.research_main_methods_round445 import skills_comparison


def scores(values):
    return {name: dict(reward=value) for name, value in values.items()}


def test_beating_base_without_beating_static_control_does_not_promote():
    candidate = scores(dict(a=1., b=.5))
    base = scores(dict(a=1., b=0.))
    static = scores(dict(a=1., b=1.))
    assert not skills_comparison(candidate, base, static, ['a', 'b'])['improved']


def test_strict_gain_and_non_decreasing_reward_promotes_on_fixed_tasks():
    candidate = scores(dict(a=1., b=1., c=1.))
    base = scores(dict(a=1., b=0., c=0.))
    static = scores(dict(a=1., b=.5, c=1.))
    assert skills_comparison(candidate, base, static, ['a', 'b', 'c'])['improved']
