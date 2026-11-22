"""Reward-blind policy-only power weights and diagnostics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def compute_power_weights(scores: Sequence[float], alpha: float) -> list[float]:
    """Return task-local SNIS weights using only policy-derived scores."""
    if alpha < 1.0:
        raise ValueError("alpha must be >= 1")
    if not scores:
        raise ValueError("scores must not be empty")
    values = [float(value) for value in scores]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("scores must all be finite")
    if alpha == 1.0:
        uniform = 1.0 / len(values)
        return [uniform] * len(values)
    logits = [(alpha - 1.0) * value for value in values]
    maximum = max(logits)
    shifted = [math.exp(value - maximum) for value in logits]
    denominator = math.fsum(shifted)
    return [value / denominator for value in shifted]


def effective_sample_size(weights: Sequence[float]) -> float:
    if not weights:
        raise ValueError("weights must not be empty")
    total = math.fsum(weights)
    if total <= 0 or not math.isfinite(total):
        raise ValueError("weights must have positive finite mass")
    normalized = [float(value) / total for value in weights]
    return 1.0 / math.fsum(value * value for value in normalized)


def ess_ratio_at_alpha(scores: Sequence[float], alpha: float) -> float:
    """Return ESS divided by candidate count for a task-local power distribution."""
    weights = compute_power_weights(scores, alpha)
    return effective_sample_size(weights) / len(weights)


def calibrate_alpha_for_ess(
    scores: Sequence[float],
    target_ratio: float,
    *,
    tolerance: float = 1e-10,
    max_iterations: int = 200,
) -> float:
    """Find the largest alpha whose task-local ESS ratio meets the target.

    The solution uses only scores. If all scores are equal, every alpha has the
    same weights and the maximum admissible alpha is unbounded.
    """
    values = [float(value) for value in scores]
    if not values:
        raise ValueError("scores must not be empty")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("scores must all be finite")
    if not 0 < target_ratio <= 1:
        raise ValueError("target_ratio must be in (0, 1]")
    minimum_ratio = 1.0 / len(values)
    if target_ratio < minimum_ratio:
        raise ValueError(
            f"target_ratio must be at least 1/K ({minimum_ratio:g})"
        )
    if target_ratio == 1:
        return 1.0
    if max(values) == min(values):
        return math.inf

    average = math.fsum(values) / len(values)
    variance = math.fsum((value - average) ** 2 for value in values) / len(values)
    scale = max(math.sqrt(variance), 1e-300)
    low_beta = 0.0
    high_beta = 1.0 / scale
    while ess_ratio_at_alpha(values, 1.0 + high_beta) > target_ratio:
        high_beta *= 2.0
        if not math.isfinite(high_beta):
            return math.inf

    for _ in range(max_iterations):
        middle = (low_beta + high_beta) / 2.0
        ratio = ess_ratio_at_alpha(values, 1.0 + middle)
        if ratio >= target_ratio:
            low_beta = middle
        else:
            high_beta = middle
        if high_beta - low_beta <= tolerance * max(1.0, high_beta):
            break
    return 1.0 + low_beta


def calibrate_global_alpha_for_mean_ess(
    task_scores: Mapping[str, Sequence[float]],
    target_ratio: float,
    *,
    tolerance: float = 1e-10,
    max_iterations: int = 200,
) -> float:
    """Find one alpha whose task-macro mean ESS ratio matches the target."""
    if not task_scores:
        raise ValueError("task_scores must not be empty")
    if not 0 < target_ratio <= 1:
        raise ValueError("target_ratio must be in (0, 1]")
    minimum_mean = math.fsum(1.0 / len(scores) for scores in task_scores.values()) / len(
        task_scores
    )
    if target_ratio < minimum_mean:
        raise ValueError(
            f"target_ratio must be at least the mean 1/K ({minimum_mean:g})"
        )
    if target_ratio == 1:
        return 1.0

    def mean_ratio(alpha: float) -> float:
        return math.fsum(
            ess_ratio_at_alpha(scores, alpha) for scores in task_scores.values()
        ) / len(task_scores)

    low_alpha = 1.0
    high_alpha = 2.0
    while mean_ratio(high_alpha) > target_ratio:
        high_alpha = 1.0 + 2.0 * (high_alpha - 1.0)
        if not math.isfinite(high_alpha):
            return math.inf

    for _ in range(max_iterations):
        middle = (low_alpha + high_alpha) / 2.0
        if mean_ratio(middle) >= target_ratio:
            low_alpha = middle
        else:
            high_alpha = middle
        if high_alpha - low_alpha <= tolerance * max(1.0, high_alpha):
            break
    return low_alpha
