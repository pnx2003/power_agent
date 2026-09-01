from __future__ import annotations

import math

import pytest

from power_agent.reweight import compute_power_weights, effective_sample_size


def test_alpha_one_is_exact_uniform() -> None:
    weights = compute_power_weights([-100_000.0, -2.0, -9_999.0, -0.1], alpha=1.0)
    assert weights == [0.25, 0.25, 0.25, 0.25]


def test_log_space_weights_do_not_underflow() -> None:
    weights = compute_power_weights([-100_000.0, -100_001.0], alpha=4.0)
    assert math.isclose(sum(weights), 1.0)
    assert weights[0] > weights[1] > 0


def test_ess_uniform_and_concentrated() -> None:
    assert effective_sample_size([0.25] * 4) == 4.0
    assert effective_sample_size([1.0, 0.0, 0.0, 0.0]) == 1.0


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_power_weights([], 1.0)
    with pytest.raises(ValueError):
        compute_power_weights([0.0], 0.9)
    with pytest.raises(ValueError):
        compute_power_weights([math.nan], 2.0)
