"""Offline paired results and meaningful cut/revision counters."""

import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.analyze_v73_decision_token_power import summarize as summarize_v73


def summarize(job, baseline):
    report = summarize_v73(job, baseline)
    counts = Counter()
    for path in job.glob('*/agent/cumulative_mcmc_events.jsonl'):
        for line in path.open():
            event = json.loads(line)
            if event['event'] == 'executable_token_cut_draw':
                counts['cut_draws'] += 1
                for role in ('execution', 'write', 'empty', 'partial'):
                    counts[f'{role}_boundary_draws'] += event[f'is_{role}_boundary']
                counts['long_draws'] += event['suffix_tokens'] > 2048
            elif event['event'] == 'executable_retained_revision':
                counts['executable_revisions'] += event['executable_sequence_changed']
                counts['write_revisions'] += event['write_sequence_changed']
            elif event['event'] == 'tool_transition_cache_hit':
                counts['tool_cache_hits'] += 1
    report['mixing'] = dict(counts)
    report['mixing_scope'] = 'all logged completed and running trials; not the paired cost denominator'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', nargs='+', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    baseline = {r['task']: r for r in json.loads(
        Path('artifacts/full2_clean_latest_20261004.json').read_text())['tasks']}
    reports = [summarize(job, baseline) for job in args.jobs]
    if args.output:
        args.output.write_text(json.dumps(reports, indent=2) + '\n')
    print(json.dumps([{k: v for k, v in r.items() if k != 'tasks'} for r in reports], indent=2))


if __name__ == '__main__':
    main()
