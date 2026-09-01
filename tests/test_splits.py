from __future__ import annotations

from power_agent.splits import deterministic_split


def test_split_is_order_independent_and_disjoint() -> None:
    names = [f"task-{index}" for index in range(30)]
    first = deterministic_split(names, 20)
    second = deterministic_split(list(reversed(names)), 20)
    assert first == second
    assert len(first["dev"]) == 20
    assert set(first["dev"]).isdisjoint(first["test"])
