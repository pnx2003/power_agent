"""A user-requested global coverage gate before launching extra seeds."""
import json
from pathlib import Path

CONTROL = Path('/cpfs01/pnx/power_agent/artifacts/eight_node_round428_20261030/control.json')


def seed_admitted():
    return not CONTROL.exists() or json.loads(CONTROL.read_text()).get('core_complete', False)


def managed(policy):
    return CONTROL.exists() and policy in json.loads(CONTROL.read_text()).get('managed_policies', [])
