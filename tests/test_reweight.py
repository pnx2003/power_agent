from __future__ import annotations

import math

import pytest

from power_agent.reweight import (
    calibrate_alpha_for_ess,
    calibrate_global_alpha_for_mean_ess,
    compute_power_weights,
    effective_sample_size,
    ess_ratio_at_alpha,
)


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


def test_calibrated_alpha_hits_task_ess_target() -> None:
    scores = [-100.0, -101.0, -104.0, -110.0]
    alpha = calibrate_alpha_for_ess(scores, 0.5)
    assert alpha > 1.0
    assert ess_ratio_at_alpha(scores, alpha) == pytest.approx(0.5, abs=1e-9)


def test_calibrated_alpha_is_reward_blind_and_scale_adaptive() -> None:
    scores = [-100.0, -101.0, -104.0, -110.0]
    scaled = [value * 10 for value in scores]
    alpha = calibrate_alpha_for_ess(scores, 0.6)
    scaled_alpha = calibrate_alpha_for_ess(scaled, 0.6)
    assert (alpha - 1.0) == pytest.approx(10 * (scaled_alpha - 1.0), rel=1e-8)


def test_global_alpha_matches_mean_task_ess() -> None:
    tasks = {
        "a": [-10.0, -11.0, -12.0],
        "b": [-10.0, -10.1, -15.0],
    }
    alpha = calibrate_global_alpha_for_mean_ess(tasks, 0.7)
    observed = sum(ess_ratio_at_alpha(scores, alpha) for scores in tasks.values()) / 2
    assert observed == pytest.approx(0.7, abs=1e-9)


def test_calibration_validates_target_and_equal_scores() -> None:
    assert calibrate_alpha_for_ess([1.0, 1.0], 0.8) == math.inf
    with pytest.raises(ValueError):
        calibrate_alpha_for_ess([1.0, 2.0], 0.4)
