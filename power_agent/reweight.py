"""Reward-blind policy-only power weights and diagnostics."""

from __future__ import annotations

import math
from collections.abc import Sequence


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
