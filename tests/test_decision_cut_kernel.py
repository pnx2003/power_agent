import itertools
import math

import pytest

from power_agent.decision_cut_kernel import decision_cut_probabilities
from power_agent.power_mh_kernel import log_mh_ratio


def test_full_support_normalization_and_missing_components():
    for boundaries in ([], [0, 3]):
        law = decision_cut_probabilities([0, 1, 3, 4], 5, [0.] * 5,
                                         boundaries, windows=(1, 2, 4))
        assert sum(law.values()) == pytest.approx(1.)
        assert all(p > 0 for p in law.values())
        assert set(law) == {0, 1, 3, 4}


def test_action_start_mass_survives_long_trace():
    cuts = list(range(100000))
    law = decision_cut_probabilities(cuts, len(cuts), [0.] * len(cuts), [0, 50000])
    assert law[0] > .2
    assert law[50000] > .2
    assert sum(law.values()) == pytest.approx(1.)


def test_surprisal_component_changes_reverse_probability():
    x = decision_cut_probabilities([0, 1, 2], 3, [-.1, -4., -.1], [0])
    y = decision_cut_probabilities([0, 1, 2], 3, [-.1, -.1, -4.], [0])
    assert x[1] > y[1]


def test_flat_surprisal_fallback_stays_local_with_global_support():
    law = decision_cut_probabilities(list(range(10)), 10, [0.] * 10, [0],
                                     windows=(2,), surprise_window=2)
    # No decision signal should not spend 30% of proposals on whole-history rewinds.
    assert law[8] > law[7] + .1
    assert law[7] == pytest.approx(.02 / 10)


def scores(sequence, temperature=1.):
    result = []
    previous = 0
    for bit in sequence:
        p1 = .8 if previous else .35
        a, b = p1 ** (1 / temperature), (1 - p1) ** (1 / temperature)
        p = a / (a + b) if bit else b / (a + b)
        result.append(math.log(p))
        previous = bit
    return result


@pytest.mark.parametrize('alpha,temperature', [(2., .5), (2., .8), (1.25, .8)])
def test_enumerated_chain_preserves_power_target_with_reverse_cut(alpha, temperature):
    states = list(itertools.product((0, 1), repeat=4))
    base = [scores(s) for s in states]
    q = [sum(scores(s, temperature)) for s in states]
    # Deliberately state-dependent boundary sets, like traces with different
    # numbers of executable actions. Also state-dependent surprisal normalizers.
    laws = [decision_cut_probabilities(list(range(4)), 4, b,
            [0] + [i for i in range(1, 4) if s[i - 1] == 1], windows=(1, 2))
            for s, b in zip(states, base)]
    pi = [math.exp(alpha * sum(b)) for b in base]
    pi = [p / sum(pi) for p in pi]
    matrix = [[0.] * len(states) for _ in states]
    wrong = [[0.] * len(states) for _ in states]
    for i, x in enumerate(states):
        for cut in range(4):
            prefix_q = sum(scores(x[:cut], temperature))
            for j, y in enumerate(states):
                if x[:cut] != y[:cut]:
                    continue
                proposal = laws[i][cut] * math.exp(q[j] - prefix_q)
                for m, reverse in ((matrix, laws[j][cut]), (wrong, laws[i][cut])):
                    ratio = log_mh_ratio(alpha, sum(base[i]), sum(base[j]),
                                         q[i], q[j], laws[i][cut], reverse)
                    acceptance = min(1., math.exp(ratio))
                    m[i][j] += proposal * acceptance
                    m[i][i] += proposal * (1 - acceptance)
    assert all(sum(row) == pytest.approx(1.) for row in matrix)
    assert max(abs(pi[i] * matrix[i][j] - pi[j] * matrix[j][i])
               for i in range(16) for j in range(16)) < 1e-14
    assert max(abs(sum(pi[i] * matrix[i][j] for i in range(16)) - pi[j])
               for j in range(16)) < 1e-14
    assert max(abs(sum(pi[i] * wrong[i][j] for i in range(16)) - pi[j])
               for j in range(16)) > 1e-4
