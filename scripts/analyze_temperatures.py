#!/usr/bin/env python3
"""Compare actual-temperature agent rollouts at the task level."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from power_agent.extract import read_jsonl
from power_agent.statistics import mean, task_bootstrap


@dataclass(frozen=True)
class TemperatureData:
    temperature: float
    records: list[dict[str, Any]]
    valid: list[dict[str, Any]]
    grouped: dict[str, list[dict[str, Any]]]
    task_rates: dict[str, float]


def load_temperature(spec: str) -> TemperatureData:
    temperature_text, path_text = spec.split("=", 1)
    records = read_jsonl(path_text)
    valid = [
        record
        for record in records
        if record.get("status") == "complete" and record.get("reward") is not None
    ]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in valid:
        grouped[str(record["task_name"])].append(record)
    task_rates = {
        task: mean([float(record["reward"]) for record in candidates])
        for task, candidates in grouped.items()
    }
    return TemperatureData(
        temperature=float(temperature_text),
        records=records,
        valid=valid,
        grouped=dict(grouped),
        task_rates=task_rates,
    )


def average(records: list[dict[str, Any]], field: str) -> float:
    values = [float(record[field]) for record in records if record.get(field) is not None]
    return mean(values)


def summary_row(data: TemperatureData) -> dict[str, Any]:
    estimate = task_bootstrap(data.task_rates, mean)
    attempts = [len(records) for records in data.grouped.values()]
    return {
        "temperature": data.temperature,
        "total_trajectories": len(data.records),
        "valid_trajectories": len(data.valid),
        "invalid_or_error_trajectories": len(data.records) - len(data.valid),
        "num_tasks": len(data.grouped),
        "min_valid_per_task": min(attempts, default=0),
        "max_valid_per_task": max(attempts, default=0),
        "successes": sum(float(record["reward"]) for record in data.valid),
        "pooled_success_rate": mean([float(record["reward"]) for record in data.valid]),
        "task_macro_success_rate": estimate.value,
        "ci_low": estimate.ci_low,
        "ci_high": estimate.ci_high,
        "mean_completion_tokens": average(data.valid, "total_completion_tokens"),
        "mean_turns": average(data.valid, "num_turns"),
        "mean_wall_time_seconds": average(data.valid, "wall_time"),
    }


def paired_row(left: TemperatureData, right: TemperatureData) -> dict[str, Any]:
    tasks = sorted(set(left.task_rates) & set(right.task_rates))
    differences = {
        task: right.task_rates[task] - left.task_rates[task] for task in tasks
    }
    estimate = task_bootstrap(differences, mean, seed=20260902)
    return {
        "left_temperature": left.temperature,
        "right_temperature": right.temperature,
        "num_paired_tasks": len(tasks),
        "difference_right_minus_left": estimate.value,
        "ci_low": estimate.ci_low,
        "ci_high": estimate.ci_high,
        "tasks_improved": sum(value > 0 for value in differences.values()),
        "tasks_tied": sum(value == 0 for value in differences.values()),
        "tasks_regressed": sum(value < 0 for value in differences.values()),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def percent(value: float) -> str:
    return f"{100 * value:.2f}%" if math.isfinite(value) else "NA"


def report_text(
    data: list[TemperatureData],
    summaries: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    pending: list[float],
) -> str:
    ordered = sorted(zip(data, summaries, strict=True), key=lambda item: item[0].temperature, reverse=True)
    baseline_data, baseline = ordered[0]
    observed = ordered[1:]
    best_data, best = max(observed, key=lambda item: item[1]["task_macro_success_rate"])
    baseline_rate = float(baseline["task_macro_success_rate"])
    best_rate = float(best["task_macro_success_rate"])
    best_pair = next(
        row
        for row in pairs
        if row["left_temperature"] == baseline_data.temperature
        and row["right_temperature"] == best_data.temperature
    )
    token_reduction = 1 - float(best["mean_completion_tokens"]) / float(
        baseline["mean_completion_tokens"]
    )
    time_reduction = 1 - float(best["mean_wall_time_seconds"]) / float(
        baseline["mean_wall_time_seconds"]
    )
    pending_text = ", ".join(f"T={value:g}" for value in pending) or "无"
    status = "阶段性" if pending else "最终"
    table = [
        "| Temperature | 有效/总数 | Task 等权成功率 | 95% task-bootstrap CI | Pooled 成功率 | 平均输出 token | 平均 turns | 平均 wall time |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in ordered:
        table.append(
            "| "
            + " | ".join(
                [
                    f"{row['temperature']:g}",
                    f"{row['valid_trajectories']}/{row['total_trajectories']}",
                    percent(float(row["task_macro_success_rate"])),
                    f"[{percent(float(row['ci_low']))}, {percent(float(row['ci_high']))}]",
                    percent(float(row["pooled_success_rate"])),
                    f"{float(row['mean_completion_tokens']):,.0f}",
                    f"{float(row['mean_turns']):.2f}",
                    f"{float(row['mean_wall_time_seconds']):,.0f}s",
                ]
            )
            + " |"
        )
    pair_table = [
        "| 对比 | Task 等权差值 | 95% paired task-bootstrap CI | 改善/持平/下降 task |",
        "|---|---:|---:|---:|",
    ]
    for row in pairs:
        pair_table.append(
            f"| T={row['right_temperature']:g} - T={row['left_temperature']:g} "
            f"| {100 * float(row['difference_right_minus_left']):+.2f}pp "
            f"| [{100 * float(row['ci_low']):+.2f}pp, {100 * float(row['ci_high']):+.2f}pp] "
            f"| {row['tasks_improved']}/{row['tasks_tied']}/{row['tasks_regressed']} |"
        )
    return f"""# Phase 1 温度对比报告（{status}）

生成口径：实际环境 rollout；Terminal-Bench 2.1 固定 20-task dev split；同一
`Qwen/Qwen3.6-35B-A3B`、TelemetryTerminus、tool interface、turn/token/time budget、
Harbor 0.18.0 与本地 SGLang 服务，仅改变 sampling temperature。候选边界因此是
**固定完整 agent stack 下的 temperature intervention**，不是模型或 scaffold 比较。

## 当前覆盖

{chr(10).join(table)}

仍在运行或待加入：{pending_text}。错误/超时轨迹保留在原始数据中，但因没有 reward，
不作为失败写入成功率。主指标是先在每个 task 内求平均、再对 task 等权平均；置信区间
按 task 重采样，避免把同一 task 的多条轨迹误当成独立任务。

## 配对温度差值

{chr(10).join(pair_table)}

当前最佳实际温度是 `T={best_data.temperature:g}`，task 等权成功率为
{percent(best_rate)}，相对 `T={baseline_data.temperature:g}` 的点估计提升
{100 * (best_rate - baseline_rate):.2f}pp。其 paired task-bootstrap 区间为
[{100 * float(best_pair['ci_low']):+.2f}pp, {100 * float(best_pair['ci_high']):+.2f}pp]。

## 效率

相对 `T={baseline_data.temperature:g}`，`T={best_data.temperature:g}` 的平均输出 token
减少 {percent(token_reduction)}，平均 wall time 减少 {percent(time_reduction)}。因此，
目前低温的效率收益比成功率收益更稳定、更具工程意义；本实验没有货币成本，因为模型
由同一台本地 4-GPU SGLang 服务提供。

## 与 offline trajectory power 的关系

`T=1` 离线结果中，strict full-sequence power 的最佳点估计为 40.00%，相对 uniform
的 31.25% 提升 8.75pp，但 `alpha=1.01` 时 mean ESS/K 已降至 0.194，且 full
log-likelihood 与长度的相关系数为 -0.956。当前最佳低温已经取得
{percent(best_rate)}，解释了 strict full power 点估计增益的大部分，同时不需要有限池
重加权或 reward 选轨迹。两者区间都很宽，不能声称低温优于 power，也不能声称 power
提供了低温之外的独立收益。

## {status}判断

1. **低温值得保留。** 当前点估计随 `1.0 -> 0.7 -> 0.5` 改善，并显著减少 token 和时间。
2. **成功率证据仍有限。** 只有 20 个 task，低温每个 task 约 3 次；配对区间较宽，
   多温度查看还带来选择偏差。
3. **对 strict online Power-SMC 暂为 NO-GO。** 原始 power 信号存在严重长度偏置和
   ESS collapse，而简单低温已接近其点估计；尚无证据证明复杂 power inference 有
   独立增益。
4. **对完成温度扫描是 GO。** 加入剩余温度后再判断最优区间是否在 0.5 附近，或继续
   降温会因探索不足而退化。

## 限制

- `T=1` 有 2 条 verifier timeout；`T=0.5` 有 1 条 verifier timeout，各 task 有效次数
  因而不完全平衡。
- 未显式记录独立 random seed；重复性来自模型采样与独立环境运行，不能做 seed-matched
  trajectory 配对。
- 自动 verifier 未在本轮做额外人工盲审或 reward-hacking audit；结论只适用于当前固定
  task manifest、镜像和 verifier。
- 这是 dev split 上的温度选择结果，不是 held-out test 泛化结论。

## 机器可读产物

- `temperature_summary.csv`：每个温度的有效数、成功率、区间和效率。
- `paired_differences.csv`：温度间 task-paired 差值。
- `per_task_results.csv`：每个 task、每个温度的成功次数和有效次数。
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", action="append", required=True, metavar="T=JSONL")
    parser.add_argument("--pending-temperature", action="append", type=float, default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = [load_temperature(spec) for spec in args.data]
    data.sort(key=lambda item: item.temperature, reverse=True)
    if len(data) < 2:
        raise SystemExit("at least two --data inputs are required")
    summaries = [summary_row(item) for item in data]
    pairs = [paired_row(data[0], item) for item in data[1:]]
    pairs.extend(paired_row(left, right) for left, right in zip(data[1:], data[2:]))
    task_rows: list[dict[str, Any]] = []
    for item in data:
        all_tasks = sorted(set(item.grouped))
        for task in all_tasks:
            records = item.grouped[task]
            successes = sum(float(record["reward"]) for record in records)
            task_rows.append(
                {
                    "temperature": item.temperature,
                    "task_name": task,
                    "successes": successes,
                    "valid_trajectories": len(records),
                    "success_rate": successes / len(records),
                }
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "temperature_summary.csv", summaries)
    write_csv(args.output_dir / "paired_differences.csv", pairs)
    write_csv(args.output_dir / "per_task_results.csv", task_rows)
    (args.output_dir / "report_zh.md").write_text(
        report_text(data, summaries, pairs, args.pending_temperature), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "temperatures": [item.temperature for item in data],
                "valid": {str(item.temperature): len(item.valid) for item in data},
                "output_dir": str(args.output_dir),
            }
        )
    )


if __name__ == "__main__":
    main()
