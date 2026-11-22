#!/usr/bin/env python3
"""Monitor the fixed alpha=1.15 experiment."""

import json
import sys
from pathlib import Path

def main():
    job_dir = Path("/cpfs01/pnx/terminal-bench-2-1/jobs")

    # Find the most recent job directory
    candidates = sorted(job_dir.glob("online-test37-*"), key=lambda p: p.stat().st_mtime, reverse=True)

    if not candidates:
        print("No job directory found yet. Waiting for experiment to start...")
        return

    target = candidates[0]
    print(f"Monitoring: {target.name}\n")

    # Read result.json if it exists
    result_file = target / "result.json"
    if result_file.exists():
        with open(result_file) as f:
            result = json.load(f)

        stats = result.get('stats', {})
        print(f"Progress: {stats.get('n_completed_trials', 0)}/{result.get('n_total_trials', 0)} completed")
        print(f"Running: {stats.get('n_running_trials', 0)}")
        print(f"Pending: {stats.get('n_pending_trials', 0)}")
        print(f"Errors: {stats.get('n_errored_trials', 0)}")

        evals = stats.get('evals', {})
        if evals:
            for eval_name, eval_data in evals.items():
                metrics = eval_data.get('metrics', [])
                if metrics:
                    success_rate = metrics[0].get('mean', 0)
                    print(f"\nSuccess rate: {success_rate:.2%}")
        print()

    # Check for any completed tasks with diagnostics
    completed_count = 0
    ess_values = []
    max_weights = []
    resampled_count = 0

    for task_dir in target.iterdir():
        if not task_dir.is_dir() or task_dir.name in ['agent', 'verifier', 'artifacts']:
            continue

        diag_file = task_dir / 'agent' / 'online_power_smc_diagnostics.jsonl'
        if diag_file.exists():
            completed_count += 1
            with open(diag_file) as f:
                for line in f:
                    step = json.loads(line)
                    for depth_info in step['depths']:
                        ess_values.append(depth_info['ess_ratio'])
                        max_weights.append(max(depth_info['weights']))
                        if depth_info.get('resampled'):
                            resampled_count += 1

    if completed_count > 0:
        print(f"Tasks with diagnostics: {completed_count}")
        print(f"Total depth measurements: {len(ess_values)}")
        if ess_values:
            print(f"ESS/N - Mean: {sum(ess_values)/len(ess_values):.4f}, Min: {min(ess_values):.4f}, Max: {max(ess_values):.4f}")
            print(f"Max weight - Mean: {sum(max_weights)/len(max_weights):.4f}")
            print(f"Resampling events: {resampled_count}")

            # Check if weights are differentiating
            mean_ess = sum(ess_values) / len(ess_values)
            if mean_ess < 0.9:
                print("\n✅ Weights ARE differentiating! (ESS/N < 0.9)")
            else:
                print("\n⚠️  Weights still nearly uniform (ESS/N ≈ 1.0)")

if __name__ == "__main__":
    main()
