"""Offline paired accuracy and mixing diagnostics, never imported by the actor."""

import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.analyze_v68_results import result_metadata, events_for


def summarize(job_dir, baseline):
    rows = [events_for(result_metadata(p)) for p in sorted(job_dir.glob('*/result.json'))]
    paired = [r for r in rows if r['task'] in baseline
              and r['reward'] is not None and r['exception'] is None]
    mechanism = Counter()
    for path in job_dir.glob('*/agent/cumulative_mcmc_events.jsonl'):
        for line in path.open():
            e = json.loads(line)
            if e['event'] == 'decision_token_cut_draw':
                mechanism['cut_draws'] += 1
                mechanism['boundary_draws'] += e['is_action_boundary']
                mechanism['long_draws'] += e['suffix_tokens'] > 2048
            elif e['event'] == 'decision_retained_command_revision':
                mechanism['retained_command_revisions'] += 1
    old_events = Counter()
    for row in rows:
        old_events.update(row.get('sampling', {}))
    denominator = sum(baseline[r['task']]['n_output_tokens'] for r in paired)
    return dict(job=str(job_dir), completed_results=len(rows),
                passed=sum(r['reward'] == 1 for r in rows),
                errors=dict(Counter((r['exception'] or {}).get('exception_type')
                                    for r in rows if r['exception'] is not None)),
                returned_output_tokens=sum(r['n_output_tokens'] for r in rows),
                returned_input_tokens=sum(r['n_input_tokens'] for r in rows),
                paired=dict(tasks=len(paired), new_passed=sum(r['reward'] == 1 for r in paired),
                            full2_passed=sum(baseline[r['task']]['reward'] == 1 for r in paired),
                            decode_ratio=(sum(r['n_output_tokens'] for r in paired) / denominator
                                          if denominator else None),
                            gains=[r['task'] for r in paired if r['reward'] == 1
                                   and baseline[r['task']]['reward'] == 0],
                            regressions=[r['task'] for r in paired if r['reward'] == 0
                                         and baseline[r['task']]['reward'] == 1]),
                mixing=dict(mechanism), completed_trial_events=dict(old_events), tasks=rows,
                interpretation='Pilot, not independent final evaluation; returned decode excludes unknown cancelled work and GPU cost')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('jobs', nargs='+', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    baseline = {r['task']: r for r in json.loads(
        Path('artifacts/full2_clean_latest_20261004.json').read_text())['tasks']}
    reports = [summarize(job, baseline) for job in args.jobs]
    output = json.dumps(reports, indent=2) + '\n'
    if args.output:
        args.output.write_text(output)
    print(json.dumps([{k: v for k, v in r.items() if k != 'tasks'} for r in reports], indent=2))


if __name__ == '__main__':
    main()
