from __future__ import annotations

from power_agent.statistics import pairwise_ranking_accuracy, task_bootstrap


def test_pairwise_auc_ties_receive_half_credit() -> None:
    assert pairwise_ranking_accuracy([3.0, 1.0], [2.0, 1.0]) == 0.625


def test_bootstrap_unit_is_task_mapping() -> None:
    estimate = task_bootstrap(
        {"a": 0.0, "b": 1.0}, lambda values: sum(values) / len(values), n_resamples=100, seed=1
    )
    assert estimate.value == 0.5
    assert estimate.num_tasks == 2
