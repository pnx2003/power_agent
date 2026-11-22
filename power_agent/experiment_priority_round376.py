"""Defer new secondary trials while the user's primary full runs are pending."""
import json
import os
from pathlib import Path

PRIORITY=Path('/cpfs01/pnx/power_agent/artifacts/progress_confirmation_round375_20261025/primary_priority_round376.json')
REUSE_ONLY=PRIORITY.with_name('historical_control_reuse_round380.json')
SCHEDULE=PRIORITY.with_name('supplement_priority_round381.json')


def primary_pending():
    return PRIORITY.exists() and json.loads(PRIORITY.read_text()).get('primary_pending',False)


def defer(policy,seed=111,benchmark=None):
    # The user explicitly scheduled these component ablations ahead of multiseed.
    from power_agent.main_experiment_components_round404 import POLICIES
    if policy in POLICIES and seed==111:
        return False
    if os.environ.get('PAPER_BASELINES_ACTIVE_QUEUE')=='round402':
        return False
    if SCHEDULE.exists() and policy in json.loads(SCHEDULE.read_text()).get('allowed_secondary_policies',[]):
        return False
    if REUSE_ONLY.exists() and policy in json.loads(REUSE_ONLY.read_text()).get('reuse_only_policies',[]):
        return True
    if SCHEDULE.exists() and benchmark in json.loads(SCHEDULE.read_text()).get('priority_benchmarks',[]):
        return False
    return primary_pending() and (policy!='typed_adaptive_stall' or seed!=111)
