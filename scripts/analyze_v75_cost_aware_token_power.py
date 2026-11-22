"""Offline v75 results: paired full2 comparison and cost-aware cut diagnostics."""

import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.analyze_v74_executable_token_power import summarize as summarize_v74


def summarize(job,baseline):
    report=summarize_v74(job,baseline)
    counts=Counter()
    for path in job.glob('*/agent/cumulative_mcmc_events.jsonl'):
        for line in path.open():
            if not line.endswith('\n') or '"event": "cost_aware_token_cut_draw"' not in line[:120]:
                continue
            e=json.loads(line)
            counts['draws']+=1
            counts['local_rewinds_le_2048']+=e['rewound_tokens']<=2048
            counts['deep_rewinds_gt_8192']+=e['rewound_tokens']>8192
            counts['public_failure_boundaries']+=e['is_public_failure_boundary']
    report['cost_aware_cuts']=dict(counts)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('jobs',nargs='+',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    baseline={r['task']:r for r in json.loads(Path('artifacts/full2_clean_latest_20261004.json').read_text())['tasks']}
    reports=[summarize(job,baseline) for job in args.jobs]
    if args.output:
        args.output.write_text(json.dumps(reports,indent=2)+'\n')
    print(json.dumps([{k:v for k,v in r.items() if k!='tasks'} for r in reports],indent=2))


if __name__=='__main__':
    main()
