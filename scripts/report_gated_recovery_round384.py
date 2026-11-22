"""Summarize every queued variant, including incomplete and failed evaluations."""
import csv
import json
from pathlib import Path
import os
import subprocess
import sys
import urllib.request

ROOT = Path('/cpfs01/pnx/power_agent/artifacts/gated_recovery_round384_20261026')


def start_requested_continuation():
    """Execute only the day-long continuation explicitly armed for this queue."""
    destination = ROOT.parent/'day_queue_round387_20261026/newnode'
    armed = destination/'autostart.json'
    if not armed.exists() or (destination/'autostart_launch.json').exists():
        return
    # This report also runs on the coordinating host; launch only where the
    # user's existing port18600 server is local and ready.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open('http://127.0.0.1:18600/model_info', timeout=3) as response:
            model = json.load(response)
        if Path(model.get('model_path', '')).name != 'Qwen3.5-35B-A3B':
            return
    except OSError:
        return
    env = dict(os.environ)
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        env.pop(key, None)
    script = ROOT.parents[1]/'scripts/day_queue_round387.py'
    with (destination/'coordinator.log').open('a') as log:
        child = subprocess.Popen([sys.executable, str(script), '--role', 'newnode'],
            cwd=ROOT.parents[1], env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (destination/'autostart_launch.json').write_text(json.dumps(dict(pid=child.pid))+'\n')
    print('Scheduled the requested next-day queue:', child.pid)


def main():
    rows = []
    for folder in sorted((ROOT/'jobs').glob('*')):
        terminal = json.loads((folder/'terminal.json').read_text()) if (folder/'terminal.json').exists() else {}
        report = json.loads((folder/'report.json').read_text()) if (folder/'report.json').exists() else {}
        evaluations = list((folder/'runs').glob('*/s_*/evals/*.json'))
        row = dict(job=folder.name, phase=terminal.get('phase', 'running'),
                   scenarios=terminal.get('completed_units', 0),
                   passed_rounds=report.get('rounds_pass'), total_rounds=report.get('rounds_total'),
                   available_round_evaluations=len(evaluations),
                   official_sms=report.get('composite', {}).get('SMS'))
        rows.append(row)
        print(json.dumps(row))
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT/'summary.json').write_text(json.dumps(rows, indent=2)+'\n')
    if rows:
        with (ROOT/'summary.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    start_requested_continuation()


if __name__ == '__main__':
    main()
