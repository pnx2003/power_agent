from __future__ import annotations

import pytest

from power_agent.scoring import ScoreType, prefix_score, trajectory_score

RECORD = {
    "trajectory_id": "t1",
    "total_logprob": -12.0,
    "mean_token_logprob": -1.2,
    "turn_score_sum": -3.0,
    "prefix_turn_logprob": [-4.0, -12.0],
    "prefix_turn_normalized_score": [-1.0, -3.0],
    "per_turn_token_counts": [4, 6],
}


def test_three_scores_are_distinct() -> None:
    assert trajectory_score(RECORD, ScoreType.FULL) == -12.0
    assert trajectory_score(RECORD, ScoreType.MEAN_TOKEN) == -1.2
    assert trajectory_score(RECORD, ScoreType.TURN_NORMALIZED) == -3.0


def test_prefix_scores() -> None:
    assert prefix_score(RECORD, 1, ScoreType.FULL) == -4.0
    assert prefix_score(RECORD, 2, ScoreType.MEAN_TOKEN) == -1.2
    assert prefix_score(RECORD, 2, ScoreType.TURN_NORMALIZED) == -3.0


def test_invalid_score_is_not_zero_filled() -> None:
    with pytest.raises(ValueError):
        trajectory_score({"trajectory_id": "bad", "total_logprob": None}, ScoreType.FULL)
