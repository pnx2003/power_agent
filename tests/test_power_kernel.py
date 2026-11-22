import itertools
import math
from types import SimpleNamespace

import pytest

from power_agent.power_kernel import (
    cut_log_correction,
    cut_probabilities,
    token_mass_cut_probabilities,
    turn_tilt_weight,
)


def test_policy_token_mass_buckets_tokens_between_restorable_boundaries():
    turns = [
        SimpleNamespace(response=SimpleNamespace(completion_token_ids=list(range(length))))
        for length in (10, 30, 20, 40)
    ]
    assert token_mass_cut_probabilities(turns, [0, 1, 2, 3]) == pytest.approx(
        {0: 0.1, 1: 0.3, 2: 0.2, 3: 0.4})
    assert token_mass_cut_probabilities(turns, [0, 3]) == pytest.approx(
        {0: 0.6, 3: 0.4})


def test_recent_mixture_preserves_reverse_support_when_recent_window_moves():
    current = cut_probabilities([0, 1, 2, 53, 54, 55, 63])
    proposed = cut_probabilities([0, 1, 2, 53, 60, 61, 62, 63])
    assert all(value > 0 for value in proposed.values())
    assert sum(current.values()) == pytest.approx(1)
    assert sum(proposed.values()) == pytest.approx(1)
    assert cut_log_correction(53, current, proposed) == pytest.approx(
        math.log(proposed[53] / current[53]))
    assert cut_log_correction(53, current, {60: 1}) == -math.inf


def test_turn_tilt_uses_actual_sequence_proposal_correction():
    current = SimpleNamespace(base_logprobs=[-0.2, -0.8], proposal_logprobs=[-0.4, -0.9])
    assert turn_tilt_weight([current], 2) == pytest.approx(-1 + 1.3 - 0.5)
    # At q=p, duplicating token length leaves the mean tilt unchanged.
    short = SimpleNamespace(base_logprobs=[-0.5], proposal_logprobs=[-0.5])
    long = SimpleNamespace(base_logprobs=[-0.5] * 100, proposal_logprobs=[-0.5] * 100)
    assert turn_tilt_weight([short], 2) == turn_tilt_weight([long], 2)


def test_variable_length_tree_recovers_detailed_balance_with_busy_and_recent_cuts():
    paths = [('e',)]
    for length in range(1, 5):
        paths.extend(prefix + ('e',) for prefix in itertools.product(('a', 'b'), repeat=length))

    def probabilities(path, start=0, proposal=False):
        values = []
        for index in range(start, len(path)):
            distribution = {'a': 0.5, 'b': 0.3, 'e': 0.2} if index < 4 else {'e': 1.0}
            if proposal:
                normalizer = sum(value ** 2 for value in distribution.values())
                distribution = {key: value ** 2 / normalizer for key, value in distribution.items()}
            values.append(distribution[path[index]])
        return math.prod(values)

    def turns(path):
        result = []
        for index, symbol in enumerate(path):
            n = 2 if symbol == 'a' else 1
            # Split each action probability over a variable number of tokens.
            base = probabilities(path[:index + 1]) / probabilities(path[:index])
            prop = probabilities(path[:index + 1], proposal=True) / probabilities(path[:index], proposal=True)
            result.append(SimpleNamespace(base_logprobs=[math.log(base) / n] * n,
                                          proposal_logprobs=[math.log(prop) / n] * n))
        return result

    def cuts(path):
        return cut_probabilities([i for i in range(len(path)) if i == 0 or path[i - 1] == 'a'],
                                 recent_probability=0.9, recent_limit=2)

    def target(path):
        return probabilities(path, proposal=True) * math.exp(turn_tilt_weight(turns(path), 2))

    def transition(a, b):
        forward, reverse = cuts(a), cuts(b)
        probability = 0
        for cut, mass in forward.items():
            if cut >= len(b) or a[:cut] != b[:cut]:
                continue
            ratio = (turn_tilt_weight(turns(b)[cut:], 2) - turn_tilt_weight(turns(a)[cut:], 2)
                     + cut_log_correction(cut, forward, reverse))
            probability += mass * probabilities(b, cut, proposal=True) * min(1, math.exp(ratio))
        return probability

    for a, b in itertools.product(paths, repeat=2):
        assert target(a) * transition(a, b) == pytest.approx(target(b) * transition(b, a), abs=1e-12)
