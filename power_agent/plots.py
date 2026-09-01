"""Required Phase-1 figures."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"full": "#2463A9", "mean_token": "#C43B32", "turn_normalized": "#2E7D4F"}
LABELS = {
    "full": "Full likelihood",
    "mean_token": "Mean-token",
    "turn_normalized": "Turn-normalized",
}


def _save(fig: Any, output_dir: Path, stem: str) -> None:
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"{stem}.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def power_vs_success(rows: list[dict[str, Any]], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for score_type in COLORS:
        selected = sorted(
            (
                row
                for row in rows
                if row.get("method") == "offline_policy_only_power"
                and row.get("score_type") == score_type
            ),
            key=lambda row: float(row["alpha"]),
        )
        ax.plot(
            [row["alpha"] for row in selected],
            [row["accuracy_expected_reward"] for row in selected],
            marker="o",
            color=COLORS[score_type],
            label=LABELS[score_type],
        )
    ax.set(xlabel="Policy power alpha", ylabel="Expected task success")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    _save(fig, output_dir, "figure_1_power_vs_success")


def alpha_vs_ess(rows: list[dict[str, Any]], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for score_type in COLORS:
        selected = sorted(
            (
                row
                for row in rows
                if row.get("method") == "offline_policy_only_power"
                and row.get("score_type") == score_type
            ),
            key=lambda row: float(row["alpha"]),
        )
        ax.plot(
            [row["alpha"] for row in selected],
            [row["mean_ess_ratio"] for row in selected],
            marker="o",
            color=COLORS[score_type],
            label=LABELS[score_type],
        )
    ax.axhline(1 / 8, color="#555555", linestyle="--", linewidth=1, label="ESS=1 at K=8")
    ax.set(xlabel="Policy power alpha", ylabel="Mean ESS / K", ylim=(0, 1.03))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    _save(fig, output_dir, "figure_2_alpha_vs_ess")


def length_bias(
    records: list[dict[str, Any]], weight_rows: list[dict[str, Any]], output_dir: Path
) -> None:
    valid = [
        record
        for record in records
        if record.get("status") == "complete" and record.get("total_logprob") is not None
    ]
    full_weights = [
        row for row in weight_rows if row["score_type"] == "full" and row["alpha"] == 4.0
    ]
    weight_by_id = {row["trajectory_id"]: row["weight"] for row in full_weights}
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    colors = ["#2E7D4F" if float(record.get("reward") or 0) > 0 else "#777777" for record in valid]
    axes[0, 0].scatter(
        [record["total_completion_tokens"] for record in valid],
        [record["total_logprob"] for record in valid],
        c=colors,
        alpha=0.72,
        s=25,
    )
    axes[0, 0].set(xlabel="Completion tokens", ylabel="Full trajectory log likelihood")
    weighted = [record for record in valid if record["trajectory_id"] in weight_by_id]
    axes[0, 1].scatter(
        [record["total_completion_tokens"] for record in weighted],
        [weight_by_id[record["trajectory_id"]] for record in weighted],
        c=[
            "#2E7D4F" if float(record.get("reward") or 0) > 0 else "#777777" for record in weighted
        ],
        alpha=0.72,
        s=25,
    )
    axes[0, 1].set(xlabel="Completion tokens", ylabel="Full-score weight (alpha=4)")
    axes[1, 0].scatter(
        [record["num_turns"] for record in weighted],
        [weight_by_id[record["trajectory_id"]] for record in weighted],
        c=[
            "#2E7D4F" if float(record.get("reward") or 0) > 0 else "#777777" for record in weighted
        ],
        alpha=0.72,
        s=25,
    )
    axes[1, 0].set(xlabel="Agent turns", ylabel="Full-score weight (alpha=4)")
    success_lengths = [
        record["total_completion_tokens"]
        for record in valid
        if float(record.get("reward") or 0) > 0
    ]
    failure_lengths = [
        record["total_completion_tokens"]
        for record in valid
        if float(record.get("reward") or 0) <= 0
    ]
    axes[1, 1].hist(
        [failure_lengths, success_lengths],
        bins=15,
        color=["#777777", "#2E7D4F"],
        label=["Failure", "Success"],
        alpha=0.75,
    )
    axes[1, 1].set(xlabel="Completion tokens", ylabel="Trajectories")
    axes[1, 1].legend(frameon=False)
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    _save(fig, output_dir, "figure_3_length_bias")


def likelihood_success(rows: list[dict[str, Any]], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    usable = [row for row in rows if math.isfinite(float(row["pairwise_auc"]))]
    x = range(len(usable))
    values = [row["pairwise_auc"] for row in usable]
    errors = [
        [value - row["ci_low"] for value, row in zip(values, usable, strict=True)],
        [row["ci_high"] - value for value, row in zip(values, usable, strict=True)],
    ]
    ax.bar(x, values, color=[COLORS[row["score_type"]] for row in usable], yerr=errors, capsize=4)
    ax.axhline(0.5, color="#555555", linestyle="--", linewidth=1)
    ax.set(
        xticks=list(x),
        xticklabels=[LABELS[row["score_type"]] for row in usable],
        ylabel="Within-task pairwise AUC",
        ylim=(0, 1),
    )
    ax.grid(axis="y", alpha=0.2)
    _save(fig, output_dir, "figure_4_likelihood_success")


def prefix_predictiveness(rows: list[dict[str, Any]], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for score_type in COLORS:
        selected = [
            row for row in rows if row["score_type"] == score_type and row["num_mixed_tasks"] > 0
        ]
        ax.plot(
            [row["prefix_turn"] for row in selected],
            [row["pairwise_auc"] for row in selected],
            marker="o",
            color=COLORS[score_type],
            label=LABELS[score_type],
        )
    ax.axhline(0.5, color="#555555", linestyle="--", linewidth=1)
    ax.set(xlabel="Observed prefix turns", ylabel="Within-task pairwise AUC", ylim=(0, 1))
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    _save(fig, output_dir, "figure_5_prefix_predictiveness")


def temperature_baseline(rows: list[dict[str, Any]], output_dir: Path) -> None:
    selected = [
        row for row in rows if row.get("method") in {"temperature_sampling", "best_power_dev"}
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    labels = [row.get("label") or f"T={row.get('temperature')}" for row in selected]
    values = [row["accuracy_expected_reward"] for row in selected]
    ax.bar(range(len(selected)), values, color="#2463A9")
    ax.set(
        xticks=range(len(selected)), xticklabels=labels, ylabel="Mean task success", ylim=(0, 1)
    )
    ax.grid(axis="y", alpha=0.2)
    _save(fig, output_dir, "figure_6_temperature_baseline")


def make_all_figures(
    records: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    weight_rows: list[dict[str, Any]],
    auc_rows: list[dict[str, Any]],
    prefix_rows: list[dict[str, Any]],
    temperature_rows: list[dict[str, Any]],
    output_dir: str | Path,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    power_vs_success(summary_rows, output)
    alpha_vs_ess(summary_rows, output)
    length_bias(records, weight_rows, output)
    likelihood_success(auc_rows, output)
    prefix_predictiveness(prefix_rows, output)
    temperature_baseline(temperature_rows, output)
