#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from power_agent.evaluation import (
    evaluate_bounds,
    evaluate_power,
    group_by_task,
    length_diagnostic,
    likelihood_success_diagnostic,
    prefix_diagnostic,
    valid_records,
)
from power_agent.extract import read_jsonl
from power_agent.plots import make_all_figures
from power_agent.statistics import mean, task_bootstrap


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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


def markdown_table(rows: list[dict[str, Any]], fields: list[str]) -> str:
    lines = ["| " + " | ".join(fields) + " |", "|" + "|".join(["---"] * len(fields)) + "|"]
    for row in rows:
        values = []
        for field in fields:
            value = row.get(field)
            values.append(
                f"{value:.4f}" if isinstance(value, float) and math.isfinite(value) else str(value)
            )
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def temperature_summary(specs: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in specs:
        temperature_text, path_text = spec.split("=", 1)
        temperature = float(temperature_text)
        records = valid_records(read_jsonl(path_text))
        grouped = group_by_task(records)
        task_rewards = {
            task: mean([float(record["reward"]) for record in candidates])
            for task, candidates in grouped.items()
        }
        estimate = task_bootstrap(task_rewards, mean)
        rows.append(
            {
                "method": "temperature_sampling",
                "score_type": "none",
                "alpha": None,
                "temperature": temperature,
                "num_tasks": len(grouped),
                "trajectories_per_task": min(
                    (len(items) for items in grouped.values()), default=0
                ),
                "accuracy_expected_reward": estimate.value,
                "ci_low": estimate.ci_low,
                "ci_high": estimate.ci_high,
                "mean_ess": None,
                "median_ess": None,
                "mean_ess_ratio": None,
                "mean_tokens": mean(
                    [float(record["total_completion_tokens"]) for record in records]
                ),
                "mean_turns": mean([float(record["num_turns"]) for record in records]),
                "mean_wall_time": mean(
                    [
                        float(record["wall_time"])
                        for record in records
                        if record.get("wall_time") is not None
                    ]
                ),
                "label": f"Actual T={temperature:g}",
            }
        )
    return rows


def conclusion_text(
    summary: list[dict[str, Any]],
    auc: list[dict[str, Any]],
    prefix: list[dict[str, Any]],
    length: dict[str, float],
    temperatures: list[dict[str, Any]],
) -> str:
    uniform = next(row for row in summary if row["method"] == "uniform")
    full = [
        row
        for row in summary
        if row["method"] == "offline_policy_only_power" and row["score_type"] == "full"
    ]
    best_full = max(full, key=lambda row: row["accuracy_expected_reward"])
    alpha4 = next(row for row in full if row["alpha"] == 4.0)
    full_auc = next(row for row in auc if row["score_type"] == "full")
    early = next(
        (row for row in prefix if row["score_type"] == "full" and row["prefix_turn"] == 1), None
    )
    q1 = (
        "YES"
        if full_auc["ci_low"] > 0.5
        else "NO"
        if full_auc["ci_high"] < 0.5
        else "INCONCLUSIVE"
    )
    q2 = (
        "YES"
        if best_full["accuracy_expected_reward"] > uniform["accuracy_expected_reward"]
        else "NO"
    )
    strong_length_bias = length["token_count_vs_full_logprob_pearson"] < -0.8
    q3 = "LIKELY" if strong_length_bias else "NOT ESTABLISHED"
    q5 = (
        "NOT EVALUATED"
        if not temperatures
        else (
            "YES"
            if max(row["accuracy_expected_reward"] for row in temperatures)
            >= best_full["accuracy_expected_reward"]
            else "NO"
        )
    )
    q6 = "INCONCLUSIVE"
    if early and math.isfinite(early["pairwise_auc"]):
        q6 = "YES" if early["ci_low"] > 0.5 else "NO" if early["ci_high"] < 0.5 else "INCONCLUSIVE"
    go = q1 == "YES" and q2 == "YES" and not strong_length_bias and bool(temperatures)
    verdict = "GO" if go else "NO-GO"
    return f"""# Phase-1 conclusion

## Decision: {verdict}

This is a task-level analysis of independently executed Terminal-Bench trajectories. Offline power values are self-normalized importance estimates from a finite candidate pool, not independent samples from the powered target.

## Required questions

1. **Q1: Is successful-trajectory self-likelihood higher? {q1}.** Full-score within-task AUC is {full_auc["pairwise_auc"]:.4f} (95% task-bootstrap CI {full_auc["ci_low"]:.4f} to {full_auc["ci_high"]:.4f}) across {full_auc["num_mixed_tasks"]} mixed-outcome tasks.
2. **Q2: Does strict full-sequence power improve expected success? {q2}.** Uniform is {uniform["accuracy_expected_reward"]:.4f}; the best dev full-score point is alpha={best_full["alpha"]} at {best_full["accuracy_expected_reward"]:.4f}.
3. **Q3: Is improvement only a short-trajectory preference? {q3}.** Token count vs full log-likelihood Pearson correlation is {length["token_count_vs_full_logprob_pearson"]:.4f}. Compare the normalized-score curves and Figure 3 before assigning causality.
4. **Q4: How fast does ESS collapse?** At alpha=4, mean ESS/K is {alpha4["mean_ess_ratio"]:.4f} and mean ESS is {alpha4["mean_ess"]:.4f}.
5. **Q5: Can low temperature explain the gain? {q5}.** Low-temperature rows come only from actual environment reruns, never offline transformation.
6. **Q6: Does early-prefix likelihood predict success? {q6}.** Turn-1 full-score AUC is {early["pairwise_auc"] if early else math.nan:.4f} with {early["num_mixed_tasks"] if early else 0} contributing mixed tasks.

## Interpretation boundary

Mean-token and turn-normalized energies are explicit length-normalized heuristics; they are not the exact sequence-power target. Oracle Best-of-K uses reward and is reported only as an upper bound. Command-only score is omitted because parsed command spans are not strictly aligned to completion-token spans.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectories", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--expected-tasks", type=int, default=20)
    parser.add_argument("--expected-k", type=int, default=8)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--temperature-data", action="append", default=[], metavar="T=JSONL")
    args = parser.parse_args()
    records = read_jsonl(args.trajectories)
    valid = valid_records(records)
    grouped = group_by_task(valid)
    bad_counts = {
        task: len(items) for task, items in grouped.items() if len(items) != args.expected_k
    }
    if not args.allow_incomplete and (len(grouped) != args.expected_tasks or bad_counts):
        raise SystemExit(
            f"refusing incomplete analysis: tasks={len(grouped)}/{args.expected_tasks}, bad K={bad_counts}"
        )
    power_rows, weight_rows = evaluate_power(valid)
    summary = power_rows + evaluate_bounds(valid)
    auc = likelihood_success_diagnostic(valid)
    prefix = prefix_diagnostic(valid)
    length = length_diagnostic(valid, weight_rows)
    temperatures = temperature_summary(args.temperature_data)
    if temperatures:
        summary.extend(temperatures)
    best_power = max(power_rows, key=lambda row: row["accuracy_expected_reward"])
    uniform = next(row for row in summary if row["method"] == "uniform")
    temperature_plot_rows = [
        {**uniform, "method": "temperature_sampling", "label": "Standard T=1"},
        *temperatures,
        {
            **best_power,
            "method": "best_power_dev",
            "label": f"Best power: {best_power['score_type']} a={best_power['alpha']}",
        },
    ]
    output = args.output_dir
    write_csv(output / "results_summary.csv", summary)
    write_csv(output / "power_weights.csv", weight_rows)
    write_csv(output / "likelihood_success.csv", auc)
    write_csv(output / "prefix_predictiveness.csv", prefix)
    (output / "length_diagnostics.json").write_text(
        json.dumps(length, indent=2) + "\n", encoding="utf-8"
    )
    fields = [
        "method",
        "score_type",
        "alpha",
        "temperature",
        "num_tasks",
        "trajectories_per_task",
        "accuracy_expected_reward",
        "ci_low",
        "ci_high",
        "mean_ess",
        "median_ess",
        "mean_ess_ratio",
        "mean_max_weight",
        "mean_tokens",
        "mean_turns",
        "mean_wall_time",
    ]
    (output / "results_summary.md").write_text(
        "# Phase-1 results\n\n" + markdown_table(summary, fields) + "\n", encoding="utf-8"
    )
    (output / "phase1_conclusion.md").write_text(
        conclusion_text(summary, auc, prefix, length, temperatures), encoding="utf-8"
    )
    make_all_figures(valid, summary, weight_rows, auc, prefix, temperature_plot_rows, output)
    print(
        json.dumps(
            {
                "records": len(records),
                "valid": len(valid),
                "tasks": len(grouped),
                "output_dir": str(output),
            }
        )
    )


if __name__ == "__main__":
    main()
