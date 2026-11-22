"""Live process evidence and per-terminal audits for the active two-machine goal."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from scripts.audit_code_recipe_round158 import main as audit
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_grounded_repair_round73 import write

ART = ROOT / 'artifacts'
TAGS = ['qwen35_structured_action_pilot_round153_20261016',
        'qwen35_code_recipe_pilot_round158_20261016',
        'qwen35_code_recipe_remote148_round160_20261016',
        'qwen35_two_endpoint_sampling_round162_20261016']


def main():
    previous = {}
    while True:
        studies = []
        tags = list(TAGS)
        confirmation = 'qwen35_sampling_confirmation_round171_20261016'
        if all((ART / (prefix + confirmation + '.json')).exists() for prefix in ['tb21_queue_', 'tb21_analysis_']):
            tags.append(confirmation)
        pipeline_path = ART / 'sampling_confirmation_pipeline_round171_20261016.json'
        pipeline = json.loads(pipeline_path.read_text()) if pipeline_path.exists() else {}
        for tag in tags:
            queue = json.loads((ART / ('tb21_queue_' + tag + '.json')).read_text())
            analysis = json.loads((ART / ('tb21_analysis_' + tag + '.json')).read_text())
            live = [r['pid'] for r in queue['rows'] if r.get('pid') and process_live(r['pid'])]
            terminal = sum(json.loads(Path(r['outcome']).read_text()).get('phase') == 'terminal'
                           for r in queue['rows'] if Path(r['outcome']).exists())
            if 'structured_action' not in tag and terminal != previous.get(tag):
                audit(ART / ('tb21_manifest_' + tag + '.json'), analysis,
                      ART / ('sampling_mechanism_audit_' + tag + '.json'))
                previous[tag] = terminal
            studies.append(dict(tag=tag, valid=analysis['valid'], planned=analysis['planned'],
                complete=analysis['complete'], terminal=terminal,
                comparison=analysis.get('comparison', analysis.get('comparisons')),
                coordinator_pid=queue['pid'], coordinator_live=process_live(queue['pid']), live_workers=live,
                complete_cost_accounting=analysis['complete_cost_accounting']))
        settled = all(not s['coordinator_live'] and not s['live_workers'] for s in studies) and not process_live(pipeline.get('pid'))
        write(ART / 'two_endpoint_sampling_progress_round163_20261016.json', dict(
            at=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
            phase='registered_trials_settled' if settled else 'watching_live_trials',
            active_goal='109.22.128.148 and local: continue until a working method is verified',
            studies=studies, confirmation_pipeline=pipeline, task_gain_proven=False,
            scope='A settled batch is not goal completion. Require full screening and independent confirmation against fresh controls.'))
        if settled:
            return
        time.sleep(45)


if __name__ == '__main__':
    main()
