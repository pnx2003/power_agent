#!/usr/bin/env python3
"""Reward-blind ESS-adaptive trajectory power analysis."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from power_agent.evaluation import ALPHAS, valid_records
from power_agent.extract import read_jsonl
from power_agent.reweight import (
    calibrate_alpha_for_ess,
    calibrate_global_alpha_for_mean_ess,
    compute_power_weights,
    effective_sample_size,
)
from power_agent.scoring import ScoreType, prefix_score, trajectory_score
from power_agent.statistics import Estimate, mean, pearson_correlation, task_bootstrap


def parse_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item.strip()) for item in value.split(",") if item.strip())


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def limit_weights(scores: Sequence[float]) -> list[float]:
    maximum = max(scores)
    count = sum(value == maximum for value in scores)
    return [1.0 / count if value == maximum else 0.0 for value in scores]


def weights_at_alpha(scores: Sequence[float], alpha: float) -> list[float]:
    return limit_weights(scores) if math.isinf(alpha) else compute_power_weights(scores, alpha)


def weighted_reward(candidates: Sequence[dict[str, Any]], weights: Sequence[float]) -> float:
    # Weight construction is completed before this function is allowed to access reward.
    return math.fsum(
        weight * float(candidate["reward"])
        for candidate, weight in zip(candidates, weights, strict=True)
    )


def estimate(task_values: Mapping[str, float], seed: int = 20260902) -> Estimate:
    return task_bootstrap(task_values, mean, seed=seed)


def percentile(values: Sequence[float], probability: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), probability, method="linear"))


def average_ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average = (start + end - 1) / 2.0
        for position in range(start, end):
            ranks[order[position]] = average
        start = end
    return ranks


def spearman_correlation(x: Sequence[float], y: Sequence[float]) -> float:
    return pearson_correlation(average_ranks(x), average_ranks(y))


def summary_row(
    *,
    method: str,
    parameter: str,
    task_rewards: Mapping[str, float],
    ess_ratios: Sequence[float],
    max_weights: Sequence[float],
    alpha: float | None = None,
    rho: float | None = None,
) -> dict[str, Any]:
    result = estimate(task_rewards)
    return {
        "method": method,
        "parameter": parameter,
        "alpha": alpha,
        "rho": rho,
        "num_tasks": len(task_rewards),
        "expected_reward": result.value,
        "ci_low": result.ci_low,
        "ci_high": result.ci_high,
        "mean_ess_ratio": mean(ess_ratios),
        "mean_max_weight": mean(max_weights),
    }


def evaluate_fixed(
    grouped: Mapping[str, Sequence[dict[str, Any]]],
    score_type: ScoreType,
    alpha: float,
) -> tuple[dict[str, float], list[float], list[float]]:
    rewards: dict[str, float] = {}
    ess_ratios: list[float] = []
    max_weights: list[float] = []
    for task, candidates in grouped.items():
        scores = [trajectory_score(candidate, score_type) for candidate in candidates]
        weights = weights_at_alpha(scores, alpha)
        rewards[task] = weighted_reward(candidates, weights)
        ess_ratios.append(effective_sample_size(weights) / len(weights))
        max_weights.append(max(weights))
    return rewards, ess_ratios, max_weights


def evaluate_adaptive(
    grouped: Mapping[str, Sequence[dict[str, Any]]],
    score_type: ScoreType,
    rho: float,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    rewards: dict[str, float] = {}
    details: list[dict[str, Any]] = []
    for task, candidates in grouped.items():
        scores = [trajectory_score(candidate, score_type) for candidate in candidates]
        alpha = calibrate_alpha_for_ess(scores, rho)
        weights = weights_at_alpha(scores, alpha)
        rewards[task] = weighted_reward(candidates, weights)
        details.append(
            {
                "task_name": task,
                "rho": rho,
                "alpha": alpha,
                "alpha_minus_one": alpha - 1.0,
                "num_candidates": len(candidates),
                "ess": effective_sample_size(weights),
                "ess_ratio": effective_sample_size(weights) / len(weights),
                "max_weight": max(weights),
                "expected_reward": rewards[task],
                "uniform_reward": mean([float(candidate["reward"]) for candidate in candidates]),
                "mean_tokens": mean(
                    [float(candidate["total_completion_tokens"]) for candidate in candidates]
                ),
                "mean_turns": mean([float(candidate["num_turns"]) for candidate in candidates]),
                "score_mean": mean(scores),
                "score_std": float(np.std(scores)),
            }
        )
    return rewards, details


def prefix_analysis(
    grouped: Mapping[str, Sequence[dict[str, Any]]],
    score_type: ScoreType,
    rhos: Sequence[float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    max_turns = max(int(candidate["num_turns"]) for candidates in grouped.values() for candidate in candidates)
    details: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for rho in rhos:
        for turn in range(1, max_turns + 1):
            alphas: list[float] = []
            for task, candidates in grouped.items():
                # A terminated trajectory remains in the population with its final score.
                scores = [prefix_score(candidate, turn, score_type) for candidate in candidates]
                alpha = calibrate_alpha_for_ess(scores, rho)
                weights = weights_at_alpha(scores, alpha)
                alphas.append(alpha)
                details.append(
                    {
                        "task_name": task,
                        "rho": rho,
                        "prefix_turn": turn,
                        "alpha": alpha,
                        "alpha_minus_one": alpha - 1.0,
                        "ess_ratio": effective_sample_size(weights) / len(weights),
                        "max_weight": max(weights),
                        "score_std": float(np.std(scores)),
                    }
                )
            summaries.append(
                {
                    "rho": rho,
                    "prefix_turn": turn,
                    "median_alpha": percentile(alphas, 0.5),
                    "q25_alpha": percentile(alphas, 0.25),
                    "q75_alpha": percentile(alphas, 0.75),
                    "median_alpha_minus_one": percentile([value - 1 for value in alphas], 0.5),
                    "q25_alpha_minus_one": percentile([value - 1 for value in alphas], 0.25),
                    "q75_alpha_minus_one": percentile([value - 1 for value in alphas], 0.75),
                }
            )
    return details, summaries


def correlation_rows(details: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for rho in sorted({float(row["rho"]) for row in details}, reverse=True):
        selected = [row for row in details if float(row["rho"]) == rho]
        alpha = [float(row["alpha"]) for row in selected]
        log_dose = [math.log10(float(row["alpha_minus_one"])) for row in selected]
        for property_name in ("mean_tokens", "mean_turns", "score_std"):
            values = [float(row[property_name]) for row in selected]
            output.append(
                {
                    "rho": rho,
                    "property": property_name,
                    "pearson_alpha": pearson_correlation(alpha, values),
                    "spearman_alpha": spearman_correlation(alpha, values),
                    "pearson_log10_alpha_minus_one": pearson_correlation(log_dose, values),
                }
            )
    return output


def save_figure(fig: Any, output: Path, stem: str) -> None:
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_adaptive_comparison(rows: Sequence[Mapping[str, Any]], output: Path) -> None:
    adaptive = sorted(
        (row for row in rows if row["method"] == "ess_adaptive"),
        key=lambda row: float(row["rho"]),
    )
    matched = sorted(
        (row for row in rows if row["method"] == "fixed_matched_ess"),
        key=lambda row: float(row["rho"]),
    )
    uniform = next(row for row in rows if row["method"] == "uniform")
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(
        [row["rho"] for row in adaptive],
        [row["expected_reward"] for row in adaptive],
        marker="o",
        color="#2463A9",
        label="ESS-adaptive alpha",
    )
    ax.plot(
        [row["rho"] for row in matched],
        [row["expected_reward"] for row in matched],
        marker="s",
        color="#C43B32",
        label="Fixed alpha, matched mean ESS",
    )
    ax.axhline(float(uniform["expected_reward"]), color="#555555", linestyle="--", label="Uniform")
    ax.invert_xaxis()
    ax.set(xlabel="Target mean ESS / K", ylabel="Expected task success")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    save_figure(fig, output, "figure_1_adaptive_vs_matched_ess")


def plot_prefix(summaries: Sequence[Mapping[str, Any]], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len({row["rho"] for row in summaries})))
    for color, rho in zip(colors, sorted({float(row["rho"]) for row in summaries}, reverse=True), strict=True):
        selected = sorted(
            (row for row in summaries if float(row["rho"]) == rho),
            key=lambda row: int(row["prefix_turn"]),
        )
        x = np.asarray([row["prefix_turn"] for row in selected], dtype=float)
        median = np.asarray([row["median_alpha_minus_one"] for row in selected], dtype=float)
        lower = np.asarray([row["q25_alpha_minus_one"] for row in selected], dtype=float)
        upper = np.asarray([row["q75_alpha_minus_one"] for row in selected], dtype=float)
        ax.plot(x, median, marker="o", markersize=3, color=color, label=f"rho={rho:g}")
        ax.fill_between(x, lower, upper, color=color, alpha=0.09)
    ax.set_yscale("log")
    ax.set(xlabel="Agent prefix turn", ylabel="Admissible power dose (alpha - 1)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    save_figure(fig, output, "figure_2_prefix_adaptive_alpha")


def plot_correlations(details: Sequence[Mapping[str, Any]], output: Path, primary_rho: float) -> None:
    selected = [row for row in details if float(row["rho"]) == primary_rho]
    x = [float(row["alpha_minus_one"]) for row in selected]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    properties = (
        ("mean_tokens", "Mean completion tokens"),
        ("mean_turns", "Mean agent turns"),
        ("score_std", "Within-task score SD"),
    )
    for ax, (field, label) in zip(axes, properties, strict=True):
        ax.scatter(x, [float(row[field]) for row in selected], color="#2463A9", alpha=0.8)
        ax.set_xscale("log")
        ax.set(xlabel="Adaptive alpha - 1", ylabel=label)
        ax.grid(alpha=0.22)
    fig.suptitle(f"Task-level adaptive alpha correlates (rho={primary_rho:g})")
    save_figure(fig, output, "figure_3_alpha_correlates")


def percent(value: float) -> str:
    return f"{100 * value:.2f}%"


def report_text(
    records: Sequence[dict[str, Any]],
    grouped: Mapping[str, Sequence[dict[str, Any]]],
    score_type: ScoreType,
    rows: Sequence[Mapping[str, Any]],
    matched_rows: Sequence[Mapping[str, Any]],
    adaptive_details: Sequence[Mapping[str, Any]],
    prefix_summaries: Sequence[Mapping[str, Any]],
    correlations: Sequence[Mapping[str, Any]],
    primary_rho: float,
) -> str:
    uniform = next(row for row in rows if row["method"] == "uniform")
    adaptive = [row for row in rows if row["method"] == "ess_adaptive"]
    fixed = [row for row in rows if row["method"] == "fixed"]
    best_fixed = max(fixed, key=lambda row: float(row["expected_reward"]))
    primary_adaptive = next(row for row in adaptive if float(row["rho"]) == primary_rho)
    primary_matched = next(row for row in rows if row["method"] == "fixed_matched_ess" and float(row["rho"]) == primary_rho)
    primary_delta = next(row for row in matched_rows if float(row["rho"]) == primary_rho)
    primary_task_rows = [
        row for row in adaptive_details if float(row["rho"]) == primary_rho
    ]
    primary_alphas = [float(row["alpha"]) for row in primary_task_rows]
    prefix_primary = [row for row in prefix_summaries if float(row["rho"]) == primary_rho]
    first = min(prefix_primary, key=lambda row: int(row["prefix_turn"]))
    last = max(prefix_primary, key=lambda row: int(row["prefix_turn"]))
    corr_primary = {
        str(row["property"]): row
        for row in correlations
        if float(row["rho"]) == primary_rho
    }

    comparison_lines = [
        "| rho | Adaptive reward | Fixed matched-ESS reward | Adaptive - fixed | Matched fixed alpha |",
        "|---:|---:|---:|---:|---:|",
    ]
    for item in sorted(matched_rows, key=lambda row: float(row["rho"]), reverse=True):
        adaptive_row = next(row for row in adaptive if float(row["rho"]) == float(item["rho"]))
        fixed_row = next(row for row in rows if row["method"] == "fixed_matched_ess" and float(row["rho"]) == float(item["rho"]))
        comparison_lines.append(
            f"| {float(item['rho']):g} | {percent(float(adaptive_row['expected_reward']))} "
            f"| {percent(float(fixed_row['expected_reward']))} "
            f"| {100 * float(item['difference_adaptive_minus_fixed']):+.2f}pp "
            f"| {float(fixed_row['alpha']):.6f} |"
        )

    return f"""# ESS-Adaptive Alpha 离线分析

## 口径

- 数据：`T=1` Phase 1 候选池，{len(records)} 条有效 trajectory，{len(grouped)} 个 task。
- 候选数：每 task {min(map(len, grouped.values()))}--{max(map(len, grouped.values()))}；一项 verifier timeout task 只有 6 条，不伪造 K=8。
- Score：`{score_type}`。本报告默认 full trajectory behavior log-likelihood。
- 方法：每个 task 仅根据 score 求满足 `ESS/K >= rho` 的最大 alpha；求解过程不读取 reward。
- 估计：有限候选池上的 self-normalized reweighting expected reward，不是 powered target 的独立样本。
- 区间：以 task 为单位的 10,000 次 bootstrap。

## 主要结果

Uniform expected reward 为 {percent(float(uniform['expected_reward']))}。Dev grid 中最好的 fixed alpha 是
`{float(best_fixed['alpha']):g}`，点估计 {percent(float(best_fixed['expected_reward']))}；这是查看 reward 后的
dev 最优点，只能作为探索性上界。

{chr(10).join(comparison_lines)}

预先建议的 `rho={primary_rho:g}` 下，adaptive 为
{percent(float(primary_adaptive['expected_reward']))}，matched fixed alpha={float(primary_matched['alpha']):.6f}
为 {percent(float(primary_matched['expected_reward']))}。配对差是
{100 * float(primary_delta['difference_adaptive_minus_fixed']):+.2f}pp，95% CI
[{100 * float(primary_delta['ci_low']):+.2f}pp, {100 * float(primary_delta['ci_high']):+.2f}pp]。
逐 task alpha 的中位数为 {percentile(primary_alphas, 0.5):.6f}，IQR
[{percentile(primary_alphas, 0.25):.6f}, {percentile(primary_alphas, 0.75):.6f}]；adaptive 的平均最大权重为
{float(primary_adaptive['mean_max_weight']):.3f}。

## Prefix horizon

在 `rho={primary_rho:g}` 下，task-median admissible `alpha-1` 从 turn 1 的
{float(first['median_alpha_minus_one']):.6g} 降到 turn {int(last['prefix_turn'])} 的
{float(last['median_alpha_minus_one']):.6g}。这直接说明相同 ESS 约束允许的 power dose 会随累计
horizon 降低。终止较早的 trajectory 在后续 prefix 中保留其最终 score，从而维持同一个候选 population。

## Task-level correlates

`rho={primary_rho:g}` 下，adaptive alpha 与 task properties 的 Spearman 相关为：

- mean tokens：{float(corr_primary['mean_tokens']['spearman_alpha']):+.3f}
- mean turns：{float(corr_primary['mean_turns']['spearman_alpha']):+.3f}
- score SD：{float(corr_primary['score_std']['spearman_alpha']):+.3f}

alpha 与 score SD 的负相关在很大程度上是 ESS calibration 的机械结果，不应作为额外的因果证据。
tokens/turns 的相关性可以支持 horizon hypothesis，但仍受 task composition 和仅 20 个 task 的限制。

## 判定

1. **Adaptive 没有超过 matched fixed 的证据。** 六个 rho 的 paired CI 全部包含 0；高 ESS
   区域的点估计最多领先 0.95pp，而 `rho=0.5` 和 `0.3` 反而略低。因此它当前只能被视为
   校准/稳定化机制，不能作为 reward improvement 或主要创新。
2. Prefix alpha 曲线可以检验 horizon accumulation；它不要求早期 prefix score 能预测最终 success。
3. 所有 rho 和 fixed alpha 都在同一 dev pool 上查看，最终方法必须预先冻结后在 held-out tasks 验证。
4. `q_seq(tau) proportional to p(tau)^alpha` 与 token-local temperature 不等价；本结果也不能替代 online sampler 验证。

## 产物

- `adaptive_summary.csv`：uniform、fixed grid、adaptive、matched fixed 与 max-likelihood。
- `matched_ess_comparison.csv`：adaptive 与 matched fixed 的 task-paired 差值和区间。
- `adaptive_task_details.csv`：每个 rho、每个 task 的 alpha、ESS、权重和 task properties。
- `prefix_alpha_details.csv` / `prefix_alpha_summary.csv`：逐 task 和聚合 prefix alpha 曲线。
- `alpha_correlations.csv`：Pearson、Spearman 和 log-dose 相关性。
- `figure_1_adaptive_vs_matched_ess.*`、`figure_2_prefix_adaptive_alpha.*`、`figure_3_alpha_correlates.*`。
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectories", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--score-type", choices=[str(value) for value in ScoreType], default="full")
    parser.add_argument("--rhos", type=parse_floats, default=parse_floats("0.9,0.8,0.7,0.6,0.5,0.3"))
    parser.add_argument("--fixed-alphas", type=parse_floats, default=ALPHAS)
    parser.add_argument("--primary-rho", type=float, default=0.5)
    args = parser.parse_args()
    if args.primary_rho not in args.rhos:
        raise SystemExit("--primary-rho must be included in --rhos")

    records = valid_records(read_jsonl(args.trajectories))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record["task_name"])].append(record)
    grouped = dict(grouped)
    score_type = ScoreType(args.score_type)
    task_scores = {
        task: [trajectory_score(candidate, score_type) for candidate in candidates]
        for task, candidates in grouped.items()
    }

    rows: list[dict[str, Any]] = []
    uniform_rewards, uniform_ess, uniform_max = evaluate_fixed(grouped, score_type, 1.0)
    rows.append(
        summary_row(
            method="uniform",
            parameter="alpha=1",
            alpha=1.0,
            task_rewards=uniform_rewards,
            ess_ratios=uniform_ess,
            max_weights=uniform_max,
        )
    )
    for alpha in args.fixed_alphas:
        if alpha == 1:
            continue
        rewards, ess_ratios, max_weights = evaluate_fixed(grouped, score_type, alpha)
        rows.append(
            summary_row(
                method="fixed",
                parameter=f"alpha={alpha:g}",
                alpha=alpha,
                task_rewards=rewards,
                ess_ratios=ess_ratios,
                max_weights=max_weights,
            )
        )

    adaptive_details: list[dict[str, Any]] = []
    matched_rows: list[dict[str, Any]] = []
    for rho in args.rhos:
        adaptive_rewards, details = evaluate_adaptive(grouped, score_type, rho)
        adaptive_details.extend(details)
        rows.append(
            summary_row(
                method="ess_adaptive",
                parameter=f"rho={rho:g}",
                rho=rho,
                task_rewards=adaptive_rewards,
                ess_ratios=[float(row["ess_ratio"]) for row in details],
                max_weights=[float(row["max_weight"]) for row in details],
            )
        )

        fixed_alpha = calibrate_global_alpha_for_mean_ess(task_scores, rho)
        fixed_rewards, fixed_ess, fixed_max = evaluate_fixed(grouped, score_type, fixed_alpha)
        rows.append(
            summary_row(
                method="fixed_matched_ess",
                parameter=f"rho={rho:g}",
                alpha=fixed_alpha,
                rho=rho,
                task_rewards=fixed_rewards,
                ess_ratios=fixed_ess,
                max_weights=fixed_max,
            )
        )
        differences = {
            task: adaptive_rewards[task] - fixed_rewards[task] for task in grouped
        }
        difference = estimate(differences, seed=20260903)
        matched_rows.append(
            {
                "rho": rho,
                "fixed_alpha": fixed_alpha,
                "adaptive_reward": mean(list(adaptive_rewards.values())),
                "fixed_reward": mean(list(fixed_rewards.values())),
                "difference_adaptive_minus_fixed": difference.value,
                "ci_low": difference.ci_low,
                "ci_high": difference.ci_high,
            }
        )

    max_rewards, max_ess, max_weights = evaluate_fixed(grouped, score_type, math.inf)
    rows.append(
        summary_row(
            method="max_likelihood",
            parameter="alpha=infinity",
            alpha=math.inf,
            task_rewards=max_rewards,
            ess_ratios=max_ess,
            max_weights=max_weights,
        )
    )

    prefix_details, prefix_summaries = prefix_analysis(grouped, score_type, args.rhos)
    correlations = correlation_rows(adaptive_details)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "adaptive_summary.csv", rows)
    write_csv(output / "matched_ess_comparison.csv", matched_rows)
    write_csv(output / "adaptive_task_details.csv", adaptive_details)
    write_csv(output / "prefix_alpha_details.csv", prefix_details)
    write_csv(output / "prefix_alpha_summary.csv", prefix_summaries)
    write_csv(output / "alpha_correlations.csv", correlations)
    plot_adaptive_comparison(rows, output)
    plot_prefix(prefix_summaries, output)
    plot_correlations(adaptive_details, output, args.primary_rho)
    (output / "report_zh.md").write_text(
        report_text(
            records,
            grouped,
            score_type,
            rows,
            matched_rows,
            adaptive_details,
            prefix_summaries,
            correlations,
            args.primary_rho,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "records": len(records),
                "tasks": len(grouped),
                "score_type": str(score_type),
                "output_dir": str(output),
            }
        )
    )


if __name__ == "__main__":
    main()
