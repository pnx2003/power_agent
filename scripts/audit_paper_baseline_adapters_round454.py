"""Audit recorded paper-baseline transport failures without changing experiments."""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/cpfs01/pnx/power_agent')
RUN = ROOT / 'artifacts/paper_baselines_round402_20261027'
DEST = ROOT / 'artifacts/paper_baseline_adapter_audit_round454_20261031'


def audit():
    rows = []
    for job in json.loads((RUN / 'plan.json').read_text())['jobs']:
        if not job.get('counted_in_nine_evaluations'):
            continue
        directory = RUN / 'jobs' / job['id']
        folders = [directory / 'stream0', directory / 'stream1'] if job['policy'] == 'sentry_author' else [directory]
        errors, components, error_cases, halt_cases = Counter(), Counter(), set(), set()
        sources = []
        valid, passed, outcome_errors = 0, 0, Counter()
        for folder in folders:
            for name in ['gateway_errors.jsonl', 'paper_baseline_round401.jsonl']:
                path = folder / name
                if not path.exists():
                    continue
                sources.append(str(path))
                for line in path.open():
                    event = json.loads(line)
                    if name == 'gateway_errors.jsonl':
                        errors[str(event.get('error', ''))] += 1
                        if event.get('scenario'):
                            error_cases.add(event['scenario'])
                    else:
                        component = event.get('component', 'unknown')
                        components[component] += 1
                        if component == 'author_recovery_budget_exhausted' and event.get('scenario'):
                            halt_cases.add(event['scenario'])
            path = folder / 'manifest.json'
            if path.exists():
                sources.append(str(path))
                selected = {}
                for row in json.loads(path.read_text())['rows']:
                    if row.get('valid'):
                        selected.setdefault(row['task'], row)
                valid += len(selected)
                passed += sum(row['reward'] == 1 for row in selected.values())
                for row in selected.values():
                    if row['reward'] == 0 and row.get('error'):
                        outcome_errors[row['error']] += 1
        rows.append(dict(job=job['id'], benchmark=job['benchmark'], policy=job['policy'],
                         gateway_errors=dict(errors), gateway_error_cases=sorted(error_cases),
                         components=dict(components), recovery_halt_cases=sorted(halt_cases),
                         skills_selected_valid=valid if job['benchmark'] == 'skillsbench' else None,
                         skills_selected_passed=passed if job['benchmark'] == 'skillsbench' else None,
                         zero_reward_outcome_errors=dict(outcome_errors), sources=sources))
    DEST.mkdir(parents=True, exist_ok=True)
    output = dict(at=datetime.now(timezone.utc).isoformat(), rows=rows,
                  interpretation='Cumulative gateway error events are not unique failed trials. '
                  'No automatic score deletion, relabeling of valid zeros, or rerun is performed.')
    (DEST / 'audit.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    return output


if __name__ == '__main__':
    result = audit()
    for row in result['rows']:
        print(row['job'], 'gateway_errors=', sum(row['gateway_errors'].values()),
              'history_errors=', sum(n for e, n in row['gateway_errors'].items() if 'unabridged' in e),
              'halt_cases=', len(row['recovery_halt_cases']))
