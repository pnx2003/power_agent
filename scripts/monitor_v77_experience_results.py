"""Keep a local results artifact current while the already authorized queues run."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from scripts.check_v77_experience_results import check, ROOT


def main():
    manifest = json.loads((ROOT/'artifacts/v77_full89_launch_20261005.json').read_text())
    state_file = ROOT/'artifacts/v77_results_monitor_state_20261005.json'
    monitor_state = dict(pid=os.getpid(), interval_seconds=300,
                 source='completed trial metadata plus active event tails',
                 online_sampling_parameters_changed=False)
    while True:
        report = check()
        alive = []
        for arm in manifest['arms']:
            state_path = Path(arm['queue_state'])
            queue_state = json.loads(state_path.read_text())
            pids = [queue_state.get('queue_pid'), queue_state.get('remaining_pid')]
            pids.extend(stage.get('pid') for stage in queue_state.get('stages', [])
                         if stage.get('status') == 'running')
            if any(pid and Path(f"/proc/{pid}/cmdline").exists() for pid in pids):
                alive.append(arm['host'])
        monitor_state.update(updated_at=datetime.now(timezone.utc).isoformat(),
                     status='monitoring' if alive else 'finished', active_queues=alive,
                     completed={str(a['host']):a['completed'] for a in report['arms']})
        state_file.write_text(json.dumps(monitor_state,indent=2)+'\n')
        if not alive:
            break
        time.sleep(300)


if __name__=='__main__':
    main()
