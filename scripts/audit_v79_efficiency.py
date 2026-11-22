"""Compare v79 on matched tasks and count snapshots after search was disabled."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.analyze_v68_results import BASE, ROOT, result_metadata


def seconds(row):
    phase = row.get('agent_execution') or {}
    if not phase.get('started_at') or not phase.get('finished_at'):
        return 0.
    return (datetime.fromisoformat(phase['finished_at'])
            - datetime.fromisoformat(phase['started_at'])).total_seconds()


def passed(row):
    return row['reward'] == 1 and row['exception'] is None


def summarize(rows):
    return dict(attempts=len(rows), passed=sum(passed(r) for r in rows),
                errors=sum(r['exception'] is not None for r in rows),
                output_tokens=sum(r['n_output_tokens'] for r in rows),
                input_tokens=sum(r['n_input_tokens'] for r in rows),
                agent_seconds=sum(seconds(r) for r in rows))


def compare(left, right):
    a, b = summarize(left), summarize(right)
    return dict(left=a, right=b,
                output_ratio_right_over_left=b['output_tokens']/a['output_tokens']
                    if a['output_tokens'] else None,
                agent_time_ratio_right_over_left=b['agent_seconds']/a['agent_seconds']
                    if a['agent_seconds'] else None,
                gained=sum(not passed(x) and passed(y) for x, y in zip(left, right)),
                lost=sum(passed(x) and not passed(y) for x, y in zip(left, right)))


def event_cost(row):
    path = Path(row['result']).parent/'agent/cumulative_mcmc_events.jsonl'
    cost = Counter()
    disabled = False
    if not path.exists():
        return cost
    for line in path.open():
        event = json.loads(line)
        kind = event['event']
        if kind == 'exact_token_proposal_failed' and event.get('outcome') == 'search_disabled_continue_live_incumbent':
            disabled = True
            cost['search_disabled_trials'] = 1
        elif kind == 'checkpoint_saved':
            cost['snapshot_seconds'] += event.get('wall_seconds', 0)
            cost['snapshots'] += 1
            if disabled:
                cost['snapshots_after_search_disabled'] += 1
                cost['snapshot_seconds_after_search_disabled'] += event.get('wall_seconds', 0)
        elif kind == 'exact_token_proposal':
            cost['proposals'] += 1
            cost['accepted'] += int(event['accepted'])
            suffix = event['proposed_tokens']-event['token_cut']
            cost['proposal_suffix_tokens'] += suffix
            cost['rejected_suffix_tokens'] += suffix*(not event['accepted'])
        elif kind == 'exact_token_stage_selected':
            cost['stages'] += 1
            cost['stages_without_scored_proposal'] += int(event['scored_proposals'] == 0)
    return cost


def existing_plain_controls():
    manifest = json.loads((ROOT/'artifacts/v78_diagnostics_launch_20261006.json').read_text())
    rows = {a: {} for a in ('base', 'guide', 'mh')}
    for cell in manifest['cells']:
        if cell['arm'] not in rows:
            continue
        for path in Path(cell['job']).glob('*/result.json'):
            row = result_metadata(path)
            rows[cell['arm']][(row['task'], cell['host'])] = row
    shared = set.intersection(*(set(r) for r in rows.values()))
    valid = [k for k in sorted(shared) if all(rows[a][k]['exception'] is None
             and rows[a][k]['reward'] is not None for a in rows)]
    return dict(shared_slots=len(shared), scored_slots=len(valid),
                arms={a: summarize([rows[a][k] for k in valid]) for a in rows})


def main():
    baseline = {r['task']: r for p in BASE.glob('*/result.json')
                for r in [result_metadata(p)]}
    rows = {arm: {} for arm in ('pure', 'proposal', 'tilted')}
    costs = {arm: Counter() for arm in rows}
    all_attempts = {arm: [] for arm in rows}
    for name in ('v79_sampling_launch_20261007.json', 'v79_sampling_full89_launch_20261007.json'):
        manifest = json.loads((ROOT/'artifacts'/name).read_text())
        for cell in manifest['cells']:
            for path in Path(cell['job']).glob('*/result.json'):
                row = result_metadata(path)
                row['seed'] = cell['seed']
                all_attempts[cell['arm']].append(row)
                costs[cell['arm']].update(event_cost(row))
                key = (row['task'], row['seed'])
                previous = rows[cell['arm']].get(key)
                if previous is None or (row['finished_at'] or '') > (previous['finished_at'] or ''):
                    rows[cell['arm']][key] = row
    paired = {}
    for arm, outcomes in rows.items():
        valid = [r for r in outcomes.values() if r['task'] in baseline
                 and r['exception'] is None and r['reward'] is not None
                 and baseline[r['task']]['exception'] is None
                 and baseline[r['task']]['reward'] is not None]
        paired[arm] = compare([baseline[r['task']] for r in valid], valid)
    shared = sorted(set.intersection(*(set(r) for r in rows.values())))
    shared_scored = [k for k in shared if all(rows[a][k]['exception'] is None
                     and rows[a][k]['reward'] is not None for a in rows)]
    controlled = {a: summarize([rows[a][k] for k in shared_scored]) for a in rows}
    report = dict(at=datetime.now(timezone.utc).isoformat(), baseline=str(BASE),
                  historical_comparison_caveat='Historical baseline uses one seed and different backend/settings; repeated baseline rows are task matches, not independent trials. Errors excluded only in scored comparisons; all attempts included in costs.',
                  all_attempts={a: summarize(r) for a, r in all_attempts.items()},
                  matched_scored_baseline=paired, three_arm_shared_scored=controlled,
                  v78_existing_plain_controls=existing_plain_controls(),
                  event_costs={a: dict(c) for a, c in costs.items()},
                  shared_task_seed_slots=len(shared), shared_scored_slots=len(shared_scored))
    output = ROOT/'artifacts/v79_efficiency_audit_20261008.json'
    output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
