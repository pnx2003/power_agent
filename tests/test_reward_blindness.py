from __future__ import annotations

import inspect

from power_agent.reweight import compute_power_weights


def test_weight_api_cannot_accept_reward() -> None:
    assert "reward" not in inspect.signature(compute_power_weights).parameters


def test_changing_rewards_cannot_change_weights() -> None:
    trajectories = [
        {"score": -12.0, "reward": 0.0},
        {"score": -10.0, "reward": 1.0},
        {"score": -15.0, "reward": 0.0},
    ]
    before = compute_power_weights([item["score"] for item in trajectories], 1.25)
    for item in trajectories:
        item["reward"] = 1.0 - item["reward"]
    after = compute_power_weights([item["score"] for item in trajectories], 1.25)
    assert before == after
