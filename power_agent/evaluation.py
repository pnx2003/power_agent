"""Join reward only after reward-blind trajectory weights have been computed."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from power_agent.reweight import compute_power_weights, effective_sample_size
from power_agent.scoring import ScoreType, prefix_score, trajectory_score
from power_agent.statistics import (
    Estimate,
    mean,
    median,
    pairwise_ranking_accuracy,
    pearson_correlation,
    task_bootstrap,
)

ALPHAS = (1.00, 1.01, 1.02, 1.05, 1.10, 1.25, 1.50, 2.00, 4.00)


def valid_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        record
        for record in records
        if record.get("status") == "complete"
        and record.get("reward") is not None
        and record.get("total_logprob") is not None
    ]


def group_by_task(records: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record["task_name"])].append(record)
    return dict(grouped)


def _estimate(values: dict[str, float], seed: int) -> Estimate:
    return task_bootstrap(values, mean, seed=seed)


def evaluate_power(
    records: Iterable[dict[str, Any]],
    *,
    alphas: Iterable[float] = ALPHAS,
    seed: int = 20260901,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    valid = valid_records(records)
    grouped = group_by_task(valid)
    rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    for score_type in ScoreType:
        for alpha in alphas:
            task_rewards: dict[str, float] = {}
            task_ess: dict[str, float] = {}
            for task, candidates in grouped.items():
                ids = [str(item["trajectory_id"]) for item in candidates]
                scores = [trajectory_score(item, score_type) for item in candidates]
                weights = compute_power_weights(scores, alpha)
                # Reward is intentionally accessed only after weights are final.
                rewards_by_id = {
                    str(item["trajectory_id"]): float(item["reward"]) for item in candidates
                }
                task_rewards[task] = math.fsum(
                    weight * rewards_by_id[trajectory_id]
                    for trajectory_id, weight in zip(ids, weights, strict=True)
                )
                ess = effective_sample_size(weights)
                task_ess[task] = ess
                for item, score, weight in zip(candidates, scores, weights, strict=True):
                    weight_rows.append(
                        {
                            "task_name": task,
                            "trajectory_id": item["trajectory_id"],
                            "score_type": str(score_type),
                            "alpha": alpha,
                            "score": score,
                            "weight": weight,
                            "ess": ess,
                            "ess_ratio": ess / len(candidates),
                            "total_completion_tokens": item["total_completion_tokens"],
                            "num_turns": item["num_turns"],
                            "reward": item["reward"],
                        }
                    )
            reward_estimate = _estimate(task_rewards, seed)
            ess_ratios = [task_ess[task] / len(grouped[task]) for task in grouped]
            rows.append(
                {
                    "method": "offline_policy_only_power",
                    "score_type": str(score_type),
                    "alpha": alpha,
                    "temperature": 1.0,
                    "num_tasks": len(grouped),
                    "trajectories_per_task": min((len(v) for v in grouped.values()), default=0),
                    "accuracy_expected_reward": reward_estimate.value,
                    "ci_low": reward_estimate.ci_low,
                    "ci_high": reward_estimate.ci_high,
                    "mean_ess": mean(list(task_ess.values())),
                    "median_ess": median(list(task_ess.values())),
                    "mean_ess_ratio": mean(ess_ratios),
                    "mean_max_weight": mean(
                        [
                            max(
                                row["weight"]
                                for row in weight_rows
                                if row["task_name"] == task
                                and row["score_type"] == str(score_type)
                                and row["alpha"] == alpha
                            )
                            for task in grouped
                        ]
                    ),
                    "mean_tokens": mean([float(r["total_completion_tokens"]) for r in valid]),
                    "mean_turns": mean([float(r["num_turns"]) for r in valid]),
                    "mean_wall_time": mean(
                        [float(r["wall_time"]) for r in valid if r.get("wall_time") is not None]
                    ),
                }
            )
    return rows, weight_rows


def evaluate_bounds(
    records: Iterable[dict[str, Any]], seed: int = 20260901
) -> list[dict[str, Any]]:
    grouped = group_by_task(valid_records(records))
    definitions = {
        "uniform": lambda candidates: mean([float(item["reward"]) for item in candidates]),
        "oracle_best_of_k": lambda candidates: max(float(item["reward"]) for item in candidates),
    }
    rows: list[dict[str, Any]] = []
    for method, function in definitions.items():
        task_values = {task: function(candidates) for task, candidates in grouped.items()}
        estimate = _estimate(task_values, seed)
        rows.append(
            {
                "method": method,
                "score_type": "none",
                "alpha": 1.0 if method == "uniform" else None,
                "temperature": 1.0,
                "num_tasks": len(grouped),
                "trajectories_per_task": min((len(v) for v in grouped.values()), default=0),
                "accuracy_expected_reward": estimate.value,
                "ci_low": estimate.ci_low,
                "ci_high": estimate.ci_high,
                "mean_ess": len(next(iter(grouped.values())))
                if grouped and method == "uniform"
                else None,
                "median_ess": len(next(iter(grouped.values())))
                if grouped and method == "uniform"
                else None,
                "mean_ess_ratio": 1.0 if method == "uniform" else None,
                "mean_tokens": mean(
                    [float(r["total_completion_tokens"]) for r in valid_records(records)]
                ),
                "mean_turns": mean([float(r["num_turns"]) for r in valid_records(records)]),
                "mean_wall_time": mean(
                    [
                        float(r["wall_time"])
                        for r in valid_records(records)
                        if r.get("wall_time") is not None
                    ]
                ),
            }
        )
    for score_type in ScoreType:
        task_values = {
            task: float(
                max(candidates, key=lambda item: trajectory_score(item, score_type))["reward"]
            )
            for task, candidates in grouped.items()
        }
        estimate = _estimate(task_values, seed)
        rows.append(
            {
                **rows[0],
                "method": "max_likelihood",
                "score_type": str(score_type),
                "alpha": None,
                "accuracy_expected_reward": estimate.value,
                "ci_low": estimate.ci_low,
                "ci_high": estimate.ci_high,
                "mean_ess": None,
                "median_ess": None,
                "mean_ess_ratio": None,
            }
        )
    return rows


def likelihood_success_diagnostic(
    records: Iterable[dict[str, Any]], seed: int = 20260901
) -> list[dict[str, Any]]:
    grouped = group_by_task(valid_records(records))
    output: list[dict[str, Any]] = []
    for score_type in ScoreType:
        task_auc: dict[str, float] = {}
        for task, candidates in grouped.items():
            success = [
                trajectory_score(item, score_type)
                for item in candidates
                if float(item["reward"]) > 0
            ]
            failure = [
                trajectory_score(item, score_type)
                for item in candidates
                if float(item["reward"]) <= 0
            ]
            if success and failure:
                task_auc[task] = pairwise_ranking_accuracy(success, failure)
        estimate = _estimate(task_auc, seed)
        output.append(
            {
                "score_type": str(score_type),
                "pairwise_auc": estimate.value,
                "ci_low": estimate.ci_low,
                "ci_high": estimate.ci_high,
                "num_mixed_tasks": estimate.num_tasks,
            }
        )
    return output


def prefix_diagnostic(
    records: Iterable[dict[str, Any]], seed: int = 20260901
) -> list[dict[str, Any]]:
    grouped = group_by_task(valid_records(records))
    max_turns = max((int(record["num_turns"]) for record in valid_records(records)), default=0)
    rows: list[dict[str, Any]] = []
    for score_type in ScoreType:
        for turn in range(1, max_turns + 1):
            task_auc: dict[str, float] = {}
            contributing_trajectories = 0
            for task, candidates in grouped.items():
                eligible = [item for item in candidates if int(item["num_turns"]) >= turn]
                success = [
                    prefix_score(item, turn, score_type)
                    for item in eligible
                    if float(item["reward"]) > 0
                ]
                failure = [
                    prefix_score(item, turn, score_type)
                    for item in eligible
                    if float(item["reward"]) <= 0
                ]
                if success and failure:
                    task_auc[task] = pairwise_ranking_accuracy(success, failure)
                    contributing_trajectories += len(eligible)
            estimate = _estimate(task_auc, seed + turn)
            rows.append(
                {
                    "score_type": str(score_type),
                    "prefix_turn": turn,
                    "pairwise_auc": estimate.value,
                    "ci_low": estimate.ci_low,
                    "ci_high": estimate.ci_high,
                    "num_mixed_tasks": estimate.num_tasks,
                    "num_trajectories": contributing_trajectories,
                }
            )
    return rows


def length_diagnostic(
    records: Iterable[dict[str, Any]], weight_rows: Iterable[dict[str, Any]] = ()
) -> dict[str, float]:
    valid = valid_records(records)
    tokens = [float(record["total_completion_tokens"]) for record in valid]
    turns = [float(record["num_turns"]) for record in valid]
    full = [float(record["total_logprob"]) for record in valid]
    rewards = [float(record["reward"]) for record in valid]
    diagnostics = {
        "token_count_vs_full_logprob_pearson": pearson_correlation(tokens, full),
        "turns_vs_full_logprob_pearson": pearson_correlation(turns, full),
        "token_count_vs_reward_pearson": pearson_correlation(tokens, rewards),
        "turns_vs_reward_pearson": pearson_correlation(turns, rewards),
    }
    alpha4 = [
        row
        for row in weight_rows
        if row.get("score_type") == "full" and float(row.get("alpha", 0)) == 4.0
    ]
    diagnostics["token_count_vs_full_weight_alpha4_pearson"] = pearson_correlation(
        [float(row["total_completion_tokens"]) for row in alpha4],
        [float(row["weight"]) for row in alpha4],
    )
    diagnostics["turns_vs_full_weight_alpha4_pearson"] = pearson_correlation(
        [float(row["num_turns"]) for row in alpha4],
        [float(row["weight"]) for row in alpha4],
    )
    diagnostics["mean_success_tokens"] = mean(
        [
            float(record["total_completion_tokens"])
            for record in valid
            if float(record["reward"]) > 0
        ]
    )
    diagnostics["mean_failure_tokens"] = mean(
        [
            float(record["total_completion_tokens"])
            for record in valid
            if float(record["reward"]) <= 0
        ]
    )
    return diagnostics
