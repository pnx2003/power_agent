"""Refresh the real-wire audit when another registered contrast trial ends."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_context_contrast_pilot_round146 import main as audit
from scripts.shared_endpoint_actor_reservations import process_live

ART = ROOT / 'artifacts'
TAG = 'qwen35_context_contrast_pilot_round146_20261016'
STATE = ART / 'context_contrast_pilot_watcher_round149_20261016.json'


def main():
    previous = None
    while True:
        queue = json.loads((ART / ('tb21_queue_' + TAG + '.json')).read_text())
        rows = queue['rows']
        terminal = 0
        for row in rows:
            path = Path(row['outcome'])
            if path.exists() and json.loads(path.read_text()).get('phase') == 'terminal':
                terminal += 1
        result = None
        if terminal != previous:
            result = audit()
            previous = terminal
        active = [r['pid'] for r in rows if r.get('pid') and process_live(r['pid'])]
        controller_live = process_live(queue['pid'])
        settled = not active and not controller_live
        state = dict(at=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                     terminal_trials=terminal, planned=len(rows), coordinator_pid=queue['pid'],
                     coordinator_live=controller_live, live_worker_pids=active,
                     phase='terminal' if settled else 'watching_registered_trials',
                     audit='artifacts/context_contrast_pilot_mechanism_audit_round146_20261016.json')
        if result is not None:
            state['last_refreshed_audit_at'] = result['at']
        temporary = STATE.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(STATE)
        if settled:
            audit()
            return
        time.sleep(45)


if __name__ == '__main__':
    main()
