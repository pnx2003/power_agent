import json
from types import SimpleNamespace

from power_agent.pairwise_action_transport import (
    PairwiseActionTransport, canonical_preference_prompt,
)


def state(content):
    return SimpleNamespace(public_history=[dict(role='system', content='terminal')],
        current_prompt='live pane', chosen_assistant=dict(role='assistant', content=content))


def test_canonical_pair_order_makes_reversal_use_identical_scoring_prefix():
    a, b = state('analysis A; command x'), state('analysis B; command y')
    forward, forward_position, identical = canonical_preference_prompt('task', a, b, {}, 'model')
    backward, backward_position, _ = canonical_preference_prompt('task', b, a, {}, 'model')
    assert forward == backward
    assert forward_position != backward_position
    assert not identical
    assert 'analysis A; command x' in forward and 'analysis B; command y' in forward


def test_comparison_values_are_pair_preferences_not_unary_cache_values():
    actor = object.__new__(PairwiseActionTransport)
    actor._pair_values = [.2, .8]
    assert actor._action_comparison_values([None, None]) == [.2, .8]


def test_pair_identical_messages_have_no_directional_preference():
    a = state('same committed message')
    _, _, identical = canonical_preference_prompt('task', a, a, {}, 'model')
    assert identical
