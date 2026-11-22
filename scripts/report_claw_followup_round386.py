"""Report every follow-up outcome alongside the same-seed exploration control."""
import csv
import json
from pathlib import Path

ROOT = Path('/cpfs01/pnx/power_agent/artifacts')
RUN = ROOT/'claw_followup_round386_20261026'


def main():
    rows = []
    folders = list((RUN/'jobs').glob('*'))
    folders.append(ROOT/'gated_recovery_round384_20261026/jobs/clawarena_fixed_explore_s333')
    for folder in sorted(folders):
        terminal = json.loads((folder/'terminal.json').read_text()) if (folder/'terminal.json').exists() else {}
        report = json.loads((folder/'report.json').read_text()) if (folder/'report.json').exists() else {}
        metrics = report.get('composite', {})
        row = dict(job=folder.name, phase=terminal.get('phase', 'running'),
                   completed_scenarios=terminal.get('completed_units', 0),
                   passed_rounds=report.get('rounds_pass'), total_rounds=report.get('rounds_total'),
                   official_sms=metrics.get('SMS'), mqs=metrics.get('MQS'), tcr=metrics.get('TCR'))
        rows.append(row)
        print(json.dumps(row))
    (RUN/'summary.json').write_text(json.dumps(rows, indent=2)+'\n')
    if rows:
        with (RUN/'summary.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
