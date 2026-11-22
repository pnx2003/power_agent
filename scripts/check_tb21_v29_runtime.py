"""Read-only runtime checks for the four declared experimental cells."""

import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def inspect(manifest):
    job = ROOT/'jobs'/manifest['job_name']
    rows, violations, started = [], [], set()
    for path in sorted(job.glob('*/agent/cumulative_mcmc_events.jsonl')):
        events = []
        for line in path.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                # A writer may still be appending the last JSONL record.
                continue
        config = next((e for e in events if e['event']=='factorial_configuration'), None)
        if config is None:
            continue
        arm, seed = config['arm'], config['sampling_seed']
        spec = manifest['cells'][arm]
        counts = Counter(e['event'] for e in events)
        root = next(e for e in events if e['event']=='root_snapshot')
        if root['version'] != manifest['version']:
            violations.append(f'{path.parent.parent.name}: unexpected implementation version')
        for key in ('search_enabled', 'review_enabled'):
            if config[key] != spec[key]:
                violations.append(f'{arm}/{seed}: {key} differs from manifest')
        if config['effective_mcmc_steps'] != (4 if spec['search_enabled'] else 0):
            violations.append(f'{arm}/{seed}: wrong effective MCMC count')
        if not spec['search_enabled'] and any(counts[k] for k in ('proposal','proposal_failed','prefix_reused')):
            violations.append(f'{arm}/{seed}: single-chain cell entered suffix search')
        if not spec['review_enabled'] and any(counts[k] for k in ('review_model_call','candidate_review','completion_repair_started')):
            violations.append(f'{arm}/{seed}: review-disabled cell entered review')
        for event in events:
            if event['event']=='publication_completed' and not event['complete']:
                violations.append(f'{arm}/{seed}: recorded trajectory publication incomplete')
        if counts['sample']:
            started.add((arm,seed))
        rows.append(dict(task=path.parent.parent.name,arm=arm,seed=seed,
            version=root['version'],samples=counts['sample'],proposals=counts['proposal'],
            reviews=counts['candidate_review'],repairs=counts['completion_repair_started'],
            published=counts['publication_completed']))
    expected={(a,s) for a in manifest['cells'] for s in manifest['seeds']}
    return dict(checked_at=datetime.now(timezone.utc).isoformat(),
        all_cells_sampling=started==expected, observed_cells=len(started),
        expected_cells=len(expected),violations=violations,trials=rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait-startup',action='store_true')
    parser.add_argument('--timeout',type=float,default=1800)
    args=parser.parse_args()
    manifest=json.loads((ROOT/'configs/artifact_mcmc_v29_factorial_manifest.json').read_text())
    deadline=time.monotonic()+args.timeout
    while True:
        report=inspect(manifest)
        if not args.wait_startup or report['all_cells_sampling'] or report['violations'] or time.monotonic()>=deadline:
            break
        time.sleep(20)
    output=ROOT/'artifacts/tb21_v29_20260915/runtime.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if report['violations']:
        raise SystemExit(2)
    if args.wait_startup and not report['all_cells_sampling']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
