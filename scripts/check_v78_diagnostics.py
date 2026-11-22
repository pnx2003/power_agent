"""Report all attempts and same-seed/task pairs without reading token arrays."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.analyze_v68_results import result_metadata

ROOT = Path('/cpfs01/pnx/power_agent')


def check():
    manifest = json.loads((ROOT/'artifacts/v78_diagnostics_launch_20261006.json').read_text())
    cells = []
    all_cells = manifest['cells']+manifest.get('feedback_repairs', [])
    full_manifest_path = ROOT/'artifacts/v78_full89_launch_20261006.json'
    full_manifest = json.loads(full_manifest_path.read_text()) if full_manifest_path.exists() else None
    if full_manifest:
        all_cells += (full_manifest.get('cells', []) + full_manifest.get('feedback_validation', [])
                      + full_manifest.get('timeout_extension_cells', []))
    superseded = {path for state in (full_manifest or {}).get('timeout_extension', {}).get('queues', {}).values()
                  for path in state.get('superseded_results', [])}
    for cell in all_cells:
        attempts = []
        latest = {}
        for path in Path(cell['job']).glob('*/result.json'):
            row = result_metadata(path)
            attempts.append(row)
            old = latest.get(row['task'])
            if old is None or (row['finished_at'] or '') > (old['finished_at'] or ''):
                latest[row['task']] = row
        rows = list(latest.values())
        proc = Path(f"/proc/{cell['pid']}/cmdline") if cell['pid'] else None
        alive = bool(proc and proc.exists() and b'scripts.run_tb21_v78_diagnostics' in proc.read_bytes())
        started = list(Path(cell['job']).glob('*/config.json'))
        cells.append(dict(arm=cell['arm'], host=cell['host'], seed=cell['seed'], pid=cell['pid'],
            job=cell['job'],
            process_alive=alive, started_directories=len(started), completed_tasks=len(rows),
            graded=sum(r['reward'] is not None for r in rows),
            passed=sum(r['reward']==1 for r in rows),
            errors=dict(Counter((r['exception'] or {}).get('exception_type') for r in rows if r['exception'])),
            attempts=len(attempts), all_attempt_output_tokens=sum(r['n_output_tokens'] for r in attempts),
            tasks=rows, all_attempts=attempts))
    base = {}
    for c in cells:
        if c['arm'] != 'base':
            continue
        for r in c['tasks']:
            if r['result'] in superseded or r['reward'] is None or r['exception'] is not None:
                continue
            key = (c['seed'], r['task'])
            if key not in base or (r['finished_at'] or '') > (base[key]['finished_at'] or ''):
                base[key] = r
    summaries = {}
    for arm in ('base', 'guide', 'mh', 'feedback'):
        selected = [c for c in cells if c['arm']==arm]
        score_cells = selected
        if arm == 'feedback' and full_manifest:
            eligible_jobs = {cell['job'] for cell in full_manifest.get('feedback_validation', [])}
            eligible_jobs.update(cell['job'] for cell in full_manifest.get('cells', [])
                                 if cell['arm']=='feedback')
            eligible_jobs.update(cell['job'] for cell in full_manifest.get('timeout_extension_cells', [])
                                 if cell['arm']=='feedback')
            score_cells = [cell for cell in selected if cell['job'] in eligible_jobs]
        latest = {}
        for c in score_cells:
            for row in c['tasks']:
                key = (c['seed'], row['task'])
                if row['reward'] is None or row['exception'] is not None or row['result'] in superseded:
                    continue
                old = latest.get(key)
                if old is None or (row['finished_at'] or '') > (old[1]['finished_at'] or ''):
                    latest[key] = (c, row)
        paired = [(r, base[key]) for key, (c, r) in latest.items()
                  if key in base and base[key]['reward'] is not None]
        summaries[arm] = dict(completed=len(latest),
            graded=len(latest), passed=sum(r['reward']==1 for c,r in latest.values()),
            all_attempt_output_tokens=sum(c['all_attempt_output_tokens'] for c in selected),
            paired_tasks=len(paired), method_pass=sum(r['reward']==1 for r,b in paired),
            base_pass=sum(b['reward']==1 for r,b in paired),
            attempts=sum(c['attempts'] for c in selected),
            errored_attempts=sum(sum(c['errors'].values()) for c in selected))
    full_tasks = full_manifest.get('full_tasks', []) if full_manifest else []
    expected_per_arm = len(full_tasks)*len(full_manifest.get('seeds', [])) if full_manifest else 0
    coverage = {arm: summaries[arm]['completed'] for arm in ('base', 'guide', 'mh', 'feedback')}
    full_suite_claim = bool(expected_per_arm and all(count >= expected_per_arm for count in coverage.values()))
    report = dict(at=datetime.now(timezone.utc).isoformat(), arms=summaries, cells=cells,
                  selection='latest valid finished attempt per task; wall-time stops awaiting 2h rerun excluded; all attempts retained and billed',
                  timeout_extension=(full_manifest or {}).get('timeout_extension'),
                  development_diagnostic=not full_suite_claim, full_suite_claim=full_suite_claim,
                  full_suite_expected_per_arm=expected_per_arm,
                  full_suite_valid_coverage=coverage)
    (ROOT/'artifacts/v78_current_results_20261006.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(at=report['at'], arms=summaries,
        cells=[{k:v for k,v in c.items() if k not in ('tasks', 'all_attempts')} for c in cells]), indent=2))
    return report


if __name__ == '__main__':
    check()
