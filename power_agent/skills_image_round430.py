"""Shared selection and provenance for the user-approved SkillsBench VM image."""
import fcntl
import json
import os
from pathlib import Path

RUN = Path('/cpfs01/pnx/power_agent/artifacts/skills_image_switch_round430_20261030')
CONFIG = RUN / 'selection.json'
LEGACY_IMAGE = 'imgc-0ab5te9uyhwdo7lfe'
LEGACY_TASKS = frozenset({'3d-scan-calc', 'citation-check', 'bike-rebalance',
    'ada-bathroom-plan-repair', 'azure-bgp-oscillation-route-leak', 'civ6-adjacency-optimizer'})


def selection():
    if not CONFIG.exists():
        return LEGACY_IMAGE, LEGACY_TASKS
    value = json.loads(CONFIG.read_text())
    return value['image_id'], frozenset(value['cached_tasks'])


def register_session(session_id, image_id):
    RUN.mkdir(parents=True, exist_ok=True)
    path = RUN / 'sessions.json'
    with (RUN / 'sessions.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        value = json.loads(path.read_text()) if path.exists() else {}
        value[session_id] = image_id
        tmp = path.with_suffix('.tmp-' + str(os.getpid()))
        tmp.write_text(json.dumps(value, indent=2))
        tmp.replace(path)


def session_image(session_id):
    path = RUN / 'sessions.json'
    return json.loads(path.read_text()).get(session_id) if path.exists() else None
