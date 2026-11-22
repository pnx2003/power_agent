"""Keep the resumed session's actual progress and final audits current."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from scripts.audit_code_recipe_round158 import main as audit_recipe
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_grounded_repair_round73 import write

ART = ROOT / 'artifacts'
TAGS = ['qwen35_structured_action_pilot_round153_20261016', 'qwen35_code_recipe_pilot_round158_20261016']


def main():
    previous = None
    while True:
        studies = []
        for tag in TAGS:
            queue = json.loads((ART / ('tb21_queue_' + tag + '.json')).read_text())
            analysis = json.loads((ART / ('tb21_analysis_' + tag + '.json')).read_text())
            live = [r['pid'] for r in queue['rows'] if r.get('pid') and process_live(r['pid'])]
            studies.append(dict(tag=tag, valid=analysis['valid'], planned=analysis['planned'],
                                complete=analysis['complete'], comparison=analysis['comparison'],
                                complete_cost_accounting=analysis['complete_cost_accounting'],
                                coordinator_pid=queue['pid'], coordinator_live=process_live(queue['pid']), live_workers=live))
        recipe_valid = studies[1]['valid']
        if recipe_valid != previous:
            audit_recipe()
            previous = recipe_valid
        settled = all(not s['coordinator_live'] and not s['live_workers'] for s in studies)
        write(ART / 'session_validation_continuation_round159_20261016.json', dict(
            at=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
            resumed_session='01a13f69-f2b1-7e60-819c-c638707b1bde',
            phase='settled' if settled else 'watching_registered_trials', studies=studies,
            transport_proof='artifacts/code_recipe_transport_round157_20261016/result.json',
            mathematical_limit='Syntax projection and lower temperature do not alone guarantee higher task success.',
            task_gain_proven=False))
        if settled:
            audit_recipe()
            return
        time.sleep(45)


if __name__ == '__main__':
    main()
