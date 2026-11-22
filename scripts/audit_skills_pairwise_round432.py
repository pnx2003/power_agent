"""Compare each control with the main method on their shared valid tasks."""
import csv
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'artifacts/eight_node_round428_20261030'
OUT = ROOT / 'artifacts/skills_comparison_audit_round432_20261031'


def valid(path, arm=None):
    data = json.loads(path.read_text())
    return {r['task']: dict(reward=r['reward'], source=str(path))
            for r in data['rows'] if r.get('valid')
            and (arm is None or r.get('arm') == arm)}


def main():
    registration = json.loads((RUN / 'registration.json').read_text())
    jobs = [j for j in registration['jobs']
            if j.get('kind') == 'adaptation' and j.get('seed') == 333]
    maps = {j['policy']: valid(Path(j['folder']) / 'manifest.json') for j in jobs}
    method = maps['skills_adapt_main428']
    target = {r['task'] for r in json.loads(
        (Path(jobs[0]['folder']) / 'manifest.json').read_text())['rows']}
    historical = valid(ROOT / 'artifacts/skillsbench_official_round312_20261019/manifest.json', 'base')
    historical = {t: r for t, r in historical.items() if t in target}
    original_count = len(historical)
    completion = valid(ROOT / 'artifacts/main_ablation_round404_20261027/local/campaign/jobs/skillsbench_fixed_base_s111/manifest.json')
    for task, row in completion.items():
        if task not in historical and task in target:
            historical[task] = row
    other = valid(ROOT / 'artifacts/research_supplement_round326_20261021/jobs/03_skillsbench_fixed_base_s111/manifest.json')
    other = {t: r for t, r in other.items() if t in target}
    comparisons, details = [], []
    controls = [(k, v) for k, v in maps.items() if k != 'skills_adapt_main428']
    controls += [('historical_base312_plus_declared_completion404', historical),
                 ('historical_base326_seed111', other)]
    for label, control in controls:
        common = sorted(set(method) & set(control))
        a = [method[t]['reward'] for t in common]
        b = [control[t]['reward'] for t in common]
        n = len(common)
        comparisons.append(dict(control=label, n=n,
            main_full_success=sum(x == 1 for x in a),
            control_full_success=sum(x == 1 for x in b),
            main_mean_reward=sum(a) / n if n else None,
            control_mean_reward=sum(b) / n if n else None,
            wins=sum(x > y for x, y in zip(a, b)),
            ties=sum(x == y for x, y in zip(a, b)),
            losses=sum(x < y for x, y in zip(a, b)),
            seed_relation='historical_seed_differs_or_unrecorded'
                if label.startswith('historical') else 'both_333'))
        for task in common:
            details.append(dict(control=label, task=task,
                main_reward=method[task]['reward'], control_reward=control[task]['reward'],
                main_source=method[task]['source'], control_source=control[task]['source']))
    report = dict(at=time.time(), main_valid=len(method),
        historical312_selected_valid=original_count,
        historical312_plus_completion_valid=len(historical),
        historical326_valid=len(other), current333_base_valid=len(maps['fixed_base']),
        current333_base_tasks_already_in_historical=len(set(maps['fixed_base']) & set(historical)),
        comparisons=comparisons, per_task=details,
        note='Historical batches remain separate, no best-of-seed selection. '
             'Full success means official reward==1; mean reward retains partial credit. '
             'Shared task does not establish equal seed or runtime.')
    OUT.mkdir(exist_ok=True)
    (OUT / 'paired_comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    with (OUT / 'paired_tasks.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    print(json.dumps({k: v for k, v in report.items() if k != 'per_task'}, indent=2))


if __name__ == '__main__':
    main()
