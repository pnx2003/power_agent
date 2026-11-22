#!/usr/bin/env python3
"""Check if selected particles are reasonable by examining final outcomes."""

import json
from pathlib import Path

def check_task_trajectory(task_dir):
    """Check one task's trajectory selection quality."""
    diag_file = task_dir / "agent" / "online_power_smc_diagnostics.jsonl"

    if not diag_file.exists():
        return None

    # Read all planning steps
    steps = []
    with open(diag_file) as f:
        for line in f:
            steps.append(json.loads(line))

    # Check final step selection
    final_step = steps[-1]
    selected_idx = final_step['selected_index']
    final_weights = final_step['final_weights']

    # Find weight rank of selected particle
    sorted_indices = sorted(range(len(final_weights)),
                           key=lambda i: final_weights[i],
                           reverse=True)
    selected_rank = sorted_indices.index(selected_idx) + 1

    # Get max weight particle
    max_idx = sorted_indices[0]
    max_weight = final_weights[max_idx]
    selected_weight = final_weights[selected_idx]

    return {
        'task': task_dir.name,
        'total_steps': len(steps),
        'selected_rank': selected_rank,
        'selected_weight': selected_weight,
        'max_weight': max_weight,
        'weight_ratio': selected_weight / max_weight if max_weight > 0 else 0,
        'final_ess': final_step['final_ess_ratio'],
    }

# Check all completed tasks
job_dir = Path("/cpfs01/pnx/power_agent/jobs/online-test37-strict-full-alpha115-20260903T152900Z")

results = []
for task_dir in job_dir.iterdir():
    if not task_dir.is_dir():
        continue
    result = check_task_trajectory(task_dir)
    if result:
        results.append(result)

if not results:
    print("没有完成的任务")
else:
    print(f"已完成任务数: {len(results)}")
    print()
    print("=" * 80)
    print("粒子选择质量分析")
    print("=" * 80)

    # Count selections by rank
    rank_counts = {}
    for r in results:
        rank = r['selected_rank']
        rank_counts[rank] = rank_counts.get(rank, 0) + 1

    print("\n选择粒子的权重排名分布:")
    for rank in sorted(rank_counts.keys()):
        count = rank_counts[rank]
        pct = count / len(results) * 100
        print(f"  Rank {rank}: {count} 次 ({pct:.1f}%)")

    # Show tasks where we didn't select top weight
    non_top_selections = [r for r in results if r['selected_rank'] > 1]
    if non_top_selections:
        print(f"\n未选择最高权重粒子的任务 ({len(non_top_selections)}):")
        for r in non_top_selections:
            print(f"  {r['task'][:40]:40s} | Rank {r['selected_rank']} | "
                  f"weight={r['selected_weight']:.4f} vs max={r['max_weight']:.4f} "
                  f"(ratio={r['weight_ratio']:.4f})")

    # Show average metrics
    avg_ess = sum(r['final_ess'] for r in results) / len(results)
    avg_selected_weight = sum(r['selected_weight'] for r in results) / len(results)

    print(f"\n平均指标:")
    print(f"  平均 ESS/N: {avg_ess:.4f}")
    print(f"  平均选择权重: {avg_selected_weight:.4f}")

    # Check if there are obvious mistakes
    print("\n⚠️  可能的问题选择（选择了低权重粒子）:")
    problematic = [r for r in results if r['weight_ratio'] < 0.1]
    if problematic:
        for r in problematic:
            print(f"  {r['task']}: 选择 rank {r['selected_rank']}, "
                  f"weight={r['selected_weight']:.4f}, 仅为最大值的 {r['weight_ratio']*100:.1f}%")
    else:
        print("  未发现明显问题 ✓")
