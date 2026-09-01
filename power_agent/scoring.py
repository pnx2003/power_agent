"""Reward-independent trajectory energy definitions."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any


class ScoreType(StrEnum):
    FULL = "full"
    MEAN_TOKEN = "mean_token"
    TURN_NORMALIZED = "turn_normalized"


def trajectory_score(record: Mapping[str, Any], score_type: ScoreType | str) -> float:
    score_type = ScoreType(score_type)
    field = {
        ScoreType.FULL: "total_logprob",
        ScoreType.MEAN_TOKEN: "mean_token_logprob",
        ScoreType.TURN_NORMALIZED: "turn_score_sum",
    }[score_type]
    value = record.get(field)
    if value is None:
        raise ValueError(
            f"trajectory {record.get('trajectory_id')} has no valid {score_type} score"
        )
    return float(value)


def prefix_score(record: Mapping[str, Any], turn: int, score_type: ScoreType | str) -> float:
    if turn < 1:
        raise ValueError("turn must be >= 1")
    score_type = ScoreType(score_type)
    full = record.get("prefix_turn_logprob") or []
    normalized = record.get("prefix_turn_normalized_score") or []
    index = min(turn, len(full)) - 1
    if index < 0:
        raise ValueError("trajectory has no scored turns")
    if score_type == ScoreType.FULL:
        return float(full[index])
    if score_type == ScoreType.TURN_NORMALIZED:
        return float(normalized[index])
    counts = record.get("per_turn_token_counts") or []
    cumulative_tokens = sum(int(value) for value in counts[: index + 1])
    if cumulative_tokens == 0:
        raise ValueError("prefix has no completion tokens")
    return float(full[index]) / cumulative_tokens
