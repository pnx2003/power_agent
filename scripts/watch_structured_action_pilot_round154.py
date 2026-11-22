"""Update completed structured-action wire audits as registered trials end."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from scripts.audit_structured_action_pilot_round154 import main as audit
from scripts.shared_endpoint_actor_reservations import process_live

ART = ROOT / 'artifacts'
TAG = 'qwen35_structured_action_pilot_round153_20261016'
STATE = ART / 'structured_action_pilot_watcher_round154_20261016.json'


def main():
    previous = None
    while True:
        queue = json.loads((ART / ('tb21_queue_' + TAG + '.json')).read_text())
        rows = queue['rows']
        ended = sum(Path(r['outcome']).exists() and json.loads(Path(r['outcome']).read_text()).get('phase') == 'terminal' for r in rows)
        if ended != previous:
            audit()
            previous = ended
        active = [r['pid'] for r in rows if r.get('pid') and process_live(r['pid'])]
        coordinator_live = process_live(queue['pid'])
        settled = not active and not coordinator_live
        state = dict(at=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), terminal=ended, planned=len(rows),
                     coordinator_pid=queue['pid'], coordinator_live=coordinator_live, live_workers=active,
                     phase='terminal' if settled else 'watching_registered_trials')
        temp = STATE.with_suffix('.tmp')
        temp.write_text(json.dumps(state, indent=2) + '\n')
        temp.replace(STATE)
        if settled:
            audit()
            return
        time.sleep(45)


if __name__ == '__main__':
    main()
