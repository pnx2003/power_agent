"""Task-level statistics for trajectory power experiments."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class Estimate:
    value: float
    ci_low: float
    ci_high: float
    num_tasks: int


def percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("values must not be empty")
    ordered = sorted(float(value) for value in values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def task_bootstrap(
    task_values: Mapping[str, T],
    statistic: Callable[[Sequence[T]], float],
    *,
    n_resamples: int = 10_000,
    seed: int = 20260901,
) -> Estimate:
    if not task_values:
        return Estimate(math.nan, math.nan, math.nan, 0)
    values = list(task_values.values())
    observed = float(statistic(values))
    rng = random.Random(seed)
    boot = [
        float(statistic([values[rng.randrange(len(values))] for _ in values]))
        for _ in range(n_resamples)
    ]
    return Estimate(observed, percentile(boot, 0.025), percentile(boot, 0.975), len(values))


def mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values) if values else math.nan


def median(values: Sequence[float]) -> float:
    return percentile(values, 0.5) if values else math.nan


def pearson_correlation(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return math.nan
    x_mean = mean(x)
    y_mean = mean(y)
    numerator = math.fsum((a - x_mean) * (b - y_mean) for a, b in zip(x, y, strict=True))
    x_norm = math.sqrt(math.fsum((a - x_mean) ** 2 for a in x))
    y_norm = math.sqrt(math.fsum((b - y_mean) ** 2 for b in y))
    return numerator / (x_norm * y_norm) if x_norm and y_norm else math.nan


def pairwise_ranking_accuracy(
    success_scores: Sequence[float], failure_scores: Sequence[float]
) -> float:
    if not success_scores or not failure_scores:
        return math.nan
    credit = 0.0
    pairs = 0
    for success in success_scores:
        for failure in failure_scores:
            pairs += 1
            credit += 1.0 if success > failure else 0.5 if success == failure else 0.0
    return credit / pairs
