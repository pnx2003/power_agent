"""Follow actual second-seed admission, then physical requests and grades."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts import monitor_full80k_round85 as observer
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_grounded_repair_round73 import write

TAG = 'qwen35_round95_seed2_20261014'
ADMISSION = ROOT / 'artifacts' / ('full80k_admission_' + TAG + '.json')
observer.QUEUE = ROOT / 'artifacts' / ('tb21_full80k_queue_' + TAG + '.json')
observer.OUTPUT = ROOT / 'artifacts' / ('full80k_live_monitor_' + TAG + '.json')
observer.HEALTH_URL = 'http://127.0.0.1:18610/health'

if __name__ == '__main__':
    previous = None
    while True:
        if observer.QUEUE.exists():
            result = observer.observe()
            summary = dict(phase=result['coordinator_phase'],
                           official_pairs=result['official_score_pairs']['evaluable_pairs'],
                           method_successes=result['official_score_pairs']['method_successes'],
                           base_successes=result['official_score_pairs']['base_successes'],
                           non80000_requests=len(result['observed_non80000_requests']))
            terminal = result['phases'].get('terminal', 0) == 178
        else:
            admission = json.loads(ADMISSION.read_text())
            live = process_live(admission['pid'])
            summary = dict(phase=admission['phase'], admission_pid=admission['pid'],
                           admission_live=live, formal_trials_started=0)
            write(observer.OUTPUT, dict(at=datetime.now(timezone.utc).isoformat(),
                monitor_pid=os.getpid(), **summary))
            terminal = not live
        if summary != previous:
            print(json.dumps(summary), flush=True)
            previous = summary
        if terminal:
            break
        time.sleep(45)
