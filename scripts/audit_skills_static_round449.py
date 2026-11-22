"""Audit the provenance and actual request seeds of the old Skills comparison."""
import collections
import json
from pathlib import Path
import time

ROOT = Path('/cpfs01/pnx/power_agent')
JOBS = ROOT / 'artifacts/eight_node_round428_20261030/skills_adaptation/jobs'
DEST = ROOT / 'artifacts/skills_static_audit_round449_20261031'


def read(path):
    return json.loads(path.read_text())


def origin(row):
    return Path(row['attempt_directory']).parents[3]


def requests(folder):
    result = collections.defaultdict(list)
    with (folder / 'physical_calls.jsonl').open() as stream:
        for line in stream:
            record = json.loads(line)
            if record.get('role') == 'main':
                result[record['scenario']].append({k: record.get(k) for k in
                    ['at', 'request_ordinal', 'native_seed', 'phase', 'parameters', 'status']})
    return result


def audit():
    main = {r['task']: r for r in read(JOBS / 'skillsbench_skills_adapt_main428_s333/manifest.json')['rows'] if r.get('valid')}
    static = {r['task']: r for r in read(JOBS / 'skillsbench_skills_adapt_static_anchor428_s333/manifest.json')['rows'] if r.get('valid')}
    tasks = sorted(main.keys() & static.keys())
    logs = {folder: requests(folder) for folder in {origin(r) for data in [main, static] for r in data.values()}}
    records = []
    for task in tasks:
        pair = {}
        for label, row in [('main', main[task]), ('static', static[task])]:
            directory = Path(row['attempt_directory'])
            official = read(directory / 'official_result.json')
            outcome = read(directory / 'outcome.json')
            started = read(directory / 'launch.json')['at']
            finished = outcome['at']
            actual = [r for r in logs[origin(row)].get(task, []) if started <= r['at'] <= finished]
            valid_attempts = [a for a in row.get('attempts', []) if a.get('valid')]
            budgets = {key: row.get(key) for key in ['cpus', 'memory_mb', 'agent_timeout_sec', 'verifier_timeout_sec']}
            pair[label] = dict(reward=row['reward'], origin=str(origin(row)),
                selected_attempt=str(directory), first_main_request=actual[0] if actual else None,
                parameter_counts=dict(collections.Counter(json.dumps(r['parameters'], sort_keys=True) for r in actual)),
                request_count=len(actual), budgets=budgets,
                image=row.get('cached_image_round394', {}).get('image_id'),
                model=official.get('model'), skill_mode=official.get('skill_mode'),
                include_task_skills=official.get('include_task_skills'),
                runtime_agent_timeout=(official.get('agent_timeout_info') or {}).get('timeout_sec'),
                official_reward=official.get('rewards', {}).get('reward'),
                outcome_reward=outcome.get('reward'), test_pass_fraction=row.get('test_pass_fraction'),
                first_valid_attempt_selected=(not valid_attempts or str(directory) == valid_attempts[0].get('attempt_directory')),
                test_summary=row.get('test_summary'))
        x, y = pair['main'], pair['static']
        first_x, first_y = x['first_main_request'], y['first_main_request']
        pair.update(task=task, initial_native_seed_matches=(first_x['native_seed'] == first_y['native_seed'])
                    if first_x and first_y else None,
            budgets_match=x['budgets'] == y['budgets'], image_matches=x['image'] == y['image'],
            reward_delta_static_minus_main=y['reward'] - x['reward'])
        records.append(pair)
    summary = dict(at=time.time(), tasks=len(tasks),
        native_seed_matches=sum(r['initial_native_seed_matches'] is True for r in records),
        native_seed_mismatches=sum(r['initial_native_seed_matches'] is False for r in records),
        native_seed_unknown=sum(r['initial_native_seed_matches'] is None for r in records),
        budget_mismatches=[r['task'] for r in records if not r['budgets_match']],
        image_pairs=dict(collections.Counter(str((r['main']['image'], r['static']['image'])) for r in records)),
        reward_record_mismatches=[dict(task=r['task'], arm=arm) for r in records for arm in ['main', 'static']
            if r[arm]['reward'] != r[arm]['outcome_reward'] or r[arm]['reward'] != r[arm]['official_reward']],
        first_valid_selection_mismatches=[dict(task=r['task'], arm=arm) for r in records for arm in ['main', 'static']
            if not r[arm]['first_valid_attempt_selected']],
        main_passed=sum(r['main']['reward'] == 1 for r in records),
        static_passed=sum(r['static']['reward'] == 1 for r in records),
        main_mean=sum(r['main']['reward'] for r in records) / len(records),
        static_mean=sum(r['static']['reward'] for r in records) / len(records),
        different_reward_tasks=[r['task'] for r in records if r['main']['reward'] != r['static']['reward']],
        comparison_type='same_tasks_unmatched_native_seeds',
        conclusion='Old seed333 aggregates are descriptive; they do not isolate the method effect. Preserve all raw results. New round445 candidates use canonical task indices matching existing base/static controls.')
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / 'audit.json').write_text(json.dumps(dict(summary=summary, tasks=records), indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    audit()
