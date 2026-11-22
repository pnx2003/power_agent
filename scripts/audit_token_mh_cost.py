"""Read-only audit of selected token-MH trials and an optional single baseline."""

import argparse
from collections import Counter
import json
from pathlib import Path


def audit(job, baseline=None):
    tasks = []
    for directory in sorted(job.iterdir()):
        result_path = directory / 'result.json'
        if not result_path.exists():
            continue
        result = json.loads(result_path.read_text())
        reward = ((result.get('verifier_result') or {}).get('rewards') or {}).get('reward')
        usage = result.get('agent_result') or {}
        row = dict(task=directory.name.split('__')[0], reward=reward,
                   generated_tokens=usage.get('n_output_tokens', 0),
                   mh_draws=0, accepts=0, proposed_suffix_tokens=0,
                   rejected_suffix_tokens=0, proposal_wall_sec=0.,
                   rejected_wall_sec=0., checkpoint_wall_sec=0., checkpoints=0,
                   busy_defers=0)
        events = directory / 'agent/cumulative_mcmc_events.jsonl'
        if events.exists():
            for line in events.open():
                event = json.loads(line)
                kind = event.get('event')
                if kind == 'exact_token_proposal':
                    suffix = event['proposed_tokens'] - event['token_cut']
                    row['mh_draws'] += 1
                    row['accepts'] += int(event['accepted'])
                    row['proposed_suffix_tokens'] += suffix
                    row['proposal_wall_sec'] += event.get('proposal_wall_seconds', 0)
                    if not event['accepted']:
                        row['rejected_suffix_tokens'] += suffix
                        row['rejected_wall_sec'] += event.get('proposal_wall_seconds', 0)
                elif kind == 'checkpoint_saved':
                    row['checkpoints'] += 1
                    row['checkpoint_wall_sec'] += event.get('wall_seconds', 0)
                elif kind == 'exact_token_stage_selected':
                    row['retained_tokens'] = event['total_tokens']
                    row['terminal_at_last_stage'] = event.get('terminal')
                elif kind == 'exact_token_mcmc_deferred':
                    row['busy_defers'] += event.get('reason') == 'incumbent_requires_live_process_state'
        if baseline:
            candidates = list(baseline.glob(row['task'] + '__*/result.json'))
            if len(candidates) == 1:
                b = json.loads(candidates[0].read_text())
                row['baseline_reward'] = ((b.get('verifier_result') or {}).get('rewards') or {}).get('reward')
                row['baseline_generated_tokens'] = (b.get('agent_result') or {}).get('n_output_tokens', 0)
        tasks.append(row)
    totals = Counter()
    for row in tasks:
        for key in ('mh_draws', 'accepts', 'proposed_suffix_tokens', 'rejected_suffix_tokens',
                    'proposal_wall_sec', 'rejected_wall_sec', 'checkpoints', 'checkpoint_wall_sec'):
            totals[key] += row[key]
    paired = [r for r in tasks if r['reward'] is not None and r.get('baseline_reward') is not None]
    return dict(interpretation='selected historical attempts; not IID accuracy or pass@4; '
                'suffix counts exclude unscored/aborted draws; checkpoint time overlaps proposal time',
                totals=dict(totals), paired=dict(tasks=len(paired),
                    power_successes=sum(r['reward'] == 1 for r in paired),
                    baseline_successes=sum(r['baseline_reward'] == 1 for r in paired),
                    power_generated_tokens=sum(r['generated_tokens'] or 0 for r in paired),
                    baseline_generated_tokens=sum(r['baseline_generated_tokens'] or 0 for r in paired)),
                tasks=tasks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = audit(args.job, args.baseline)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'tasks'}, indent=2))
