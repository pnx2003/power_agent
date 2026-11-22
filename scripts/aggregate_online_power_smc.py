#!/usr/bin/env python3
"""Aggregate ordered Online Power-SMC jobs into the requested artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


def seconds_between(start: str | None, finish: str | None) -> float | None:
    if not start or not finish:
        return None
    return (datetime.fromisoformat(finish.replace("Z", "+00:00")) - datetime.fromisoformat(start.replace("Z", "+00:00"))).total_seconds()


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def count_environment_calls(trajectory: Path) -> int:
    if not trajectory.exists():
        return 0
    data = json.loads(trajectory.read_text(encoding="utf-8"))
    return sum(len(step.get("tool_calls") or []) for step in data.get("steps") or [])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--jobs-root", type=Path, default=Path("/cpfs01/pnx/terminal-bench-2-1/jobs"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/online_power_smc"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    mappings = []
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            method, job, status = line.split("\t")[:3]
            mappings.append((method, job, status))

    trial_rows: list[dict] = []
    diagnostics_out: list[dict] = []
    for method, job, launch_status in mappings:
        job_dir = args.jobs_root / job
        for result_path in sorted(job_dir.glob("*/result.json")):
            result = json.loads(result_path.read_text(encoding="utf-8"))
            agent = result.get("agent_result") or {}
            metadata = agent.get("metadata") or {}
            online = metadata.get("online_power_smc") or {}
            diagnostics_path = result_path.parent / "agent" / "online_power_smc_diagnostics.jsonl"
            diagnostics = []
            if diagnostics_path.exists():
                for text in diagnostics_path.read_text(encoding="utf-8").splitlines():
                    if text.strip():
                        record = json.loads(text)
                        diagnostics.append(record)
                        diagnostics_out.append({"method": method, "job_name": job, "trial_name": result.get("trial_name"), **record})
            depth_rows = [depth for record in diagnostics for depth in record.get("depths", [])]
            ess = [float(depth["ess_ratio"]) for depth in depth_rows if depth.get("ess_ratio") is not None]
            alphas = [float(depth["selected_alpha"]) for depth in depth_rows if depth.get("selected_alpha") is not None]
            rewards = (result.get("verifier_result") or {}).get("rewards") or {}
            reward = rewards.get("reward")
            env_calls = online.get("environment_calls")
            if env_calls is None:
                env_calls = count_environment_calls(result_path.parent / "agent" / "trajectory.json")
            trial_rows.append({
                "method": method,
                "job_name": job,
                "launch_status": launch_status,
                "task_name": result.get("task_name"),
                "trial_name": result.get("trial_name"),
                "success": reward,
                "valid": reward is not None,
                "input_tokens": agent.get("n_input_tokens"),
                "output_tokens": agent.get("n_output_tokens"),
                "wall_time_sec": seconds_between(result.get("started_at"), result.get("finished_at")),
                "environment_calls": env_calls,
                "mean_ess_ratio": mean(ess),
                "minimum_ess_ratio": min(ess) if ess else None,
                "resampling_events": online.get("resampling_events", 0),
                "mean_selected_alpha": mean(alphas),
                "alpha_distribution": json.dumps(Counter(alphas), sort_keys=True),
                "exception": json.dumps(result.get("exception_info"), ensure_ascii=False) if result.get("exception_info") else "",
            })

    fields = list(trial_rows[0]) if trial_rows else ["method", "job_name", "task_name", "success", "valid"]
    with (args.output / "per_task_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(trial_rows)
    with (args.output / "per_turn_diagnostics.jsonl").open("w", encoding="utf-8") as handle:
        for row in diagnostics_out:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in trial_rows:
        grouped[row["method"]].append(row)
    summaries = []
    for method in ("fixed_power_smc", "adaptive_power_smc", "baseline_t05", "iid_rollout"):
        rows = grouped.get(method, [])
        valid = [row for row in rows if row["valid"]]
        all_alphas = Counter()
        for row in rows:
            all_alphas.update(json.loads(row["alpha_distribution"]))
        summaries.append({
            "method": method,
            "trials": len(rows),
            "valid_trials": len(valid),
            "successes": sum(float(row["success"]) for row in valid),
            "success_rate": mean([float(row["success"]) for row in valid]),
            "mean_input_tokens": mean([float(row["input_tokens"]) for row in rows if row["input_tokens"] is not None]),
            "mean_output_tokens": mean([float(row["output_tokens"]) for row in rows if row["output_tokens"] is not None]),
            "mean_wall_time_sec": mean([float(row["wall_time_sec"]) for row in rows if row["wall_time_sec"] is not None]),
            "mean_environment_calls": mean([float(row["environment_calls"]) for row in rows]),
            "mean_ess_ratio": mean([float(row["mean_ess_ratio"]) for row in rows if row["mean_ess_ratio"] is not None]),
            "minimum_ess_ratio": min([float(row["minimum_ess_ratio"]) for row in rows if row["minimum_ess_ratio"] is not None], default=None),
            "resampling_events": sum(int(row["resampling_events"]) for row in rows),
            "mean_selected_alpha": mean([float(row["mean_selected_alpha"]) for row in rows if row["mean_selected_alpha"] is not None]),
            "alpha_distribution": json.dumps(all_alphas, sort_keys=True),
        })
    with (args.output / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    smoke = grouped.get("smoke_fixed_power_smc", [])
    (args.output / "smoke_report.md").write_text(
        "# Online Power-SMC Smoke Report\n\n"
        f"- Trials found: {len(smoke)}\n"
        f"- Trials with verifier results: {sum(row['valid'] for row in smoke)}\n"
        f"- Trials with turn diagnostics: {sum(row['mean_ess_ratio'] is not None for row in smoke)}\n"
        f"- Branch mode: `agentbay_snapshot_branch`\n"
        f"- Root-action-only records: {sum(1 for row in diagnostics_out if row.get('method') == 'smoke_fixed_power_smc' and row.get('root_action_only_committed'))}\n",
        encoding="utf-8",
    )
    (args.output / "implementation_report.md").write_text(
        "# Online Agent Power-SMC Implementation\n\n"
        "Implemented the requested receding-horizon algorithm with full Agent-turn particles, "
        "T=0.5 dual logprobs, N=8, H=4, fixed alpha=1.01, ESS-adaptive alpha, "
        "ESS-triggered snapshot resampling, root-action ancestry, and first-action-only commit.\n\n"
        "The main experiment uses turn-normalized scores. `strict_full_score` is available as an ablation. "
        "No verifier signal is read by the planner.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
