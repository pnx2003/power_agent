#!/usr/bin/env python3
"""Monitor strict_full_score experiment and compare with turn_normalized."""

import json
from pathlib import Path

def check_experiment(job_name, mode_name):
    """Check one experiment's progress."""
    job_dir = Path(f"/cpfs01/pnx/power_agent/jobs/{job_name}")

    if not job_dir.exists():
        return None

    completed = 0
    ess_values = []
    max_weights = []

    for task_dir in job_dir.iterdir():
        if not task_dir.is_dir():
            continue
        diag = task_dir / "agent" / "online_power_smc_diagnostics.jsonl"
        if diag.exists():
            completed += 1
            with open(diag) as f:
                step = json.loads(f.readline())
                ess_values.append(step['depths'][0]['ess_ratio'])
                max_weights.append(max(step['depths'][0]['weights']))

    if completed == 0:
        return None

    return {
        'completed': completed,
        'mean_ess': sum(ess_values) / len(ess_values),
        'min_ess': min(ess_values),
        'mean_max_weight': sum(max_weights) / len(max_weights)
    }

print("=" * 60)
print("Alpha=1.15 对比实验监控")
print("=" * 60)
print()

# Turn-normalized experiment
turn_result = check_experiment(
    "online-test37-fixed-alpha115-20260903T140000Z",
    "Turn-normalized"
)

if turn_result:
    print(f"✗ Turn-normalized (score_mode=turn_normalized)")
    print(f"  已完成: {turn_result['completed']}/37")
    print(f"  平均 ESS/N: {turn_result['mean_ess']:.4f}")
    print(f"  平均 max weight: {turn_result['mean_max_weight']:.4f}")
    print(f"  状态: 权重几乎不分化 ❌")
else:
    print("✗ Turn-normalized: 检查中...")

print()

# Strict full score experiment
strict_result = check_experiment(
    "online-test37-strict-full-alpha115-20260903T152900Z",
    "Strict full score"
)

if strict_result:
    print(f"✓ Strict full score (score_mode=strict_full_score)")
    print(f"  已完成: {strict_result['completed']}/37")
    print(f"  平均 ESS/N: {strict_result['mean_ess']:.4f}")
    print(f"  平均 max weight: {strict_result['mean_max_weight']:.4f}")

    if strict_result['mean_ess'] < 0.9:
        print(f"  状态: 权重开始分化！✅")
    else:
        print(f"  状态: 仍未分化 ⚠️")
else:
    print("✓ Strict full score: 等待任务完成...")

print()
print("=" * 60)

if turn_result and strict_result:
    print("\n对比分析:")
    ess_improvement = (turn_result['mean_ess'] - strict_result['mean_ess']) / turn_result['mean_ess']
    print(f"  ESS/N 下降: {ess_improvement*100:.1f}%")
    if strict_result['mean_ess'] < 0.9:
        print("  结论: Strict full score 有效！")
    elif strict_result['mean_ess'] < turn_result['mean_ess'] - 0.05:
        print("  结论: 有改善但仍需更强alpha")
    else:
        print("  结论: 仍需调整参数")
