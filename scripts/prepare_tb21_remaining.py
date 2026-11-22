"""Freeze the missing TB2.1 tasks for the second four-GPU model replica."""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare(root=ROOT):
    def read(path):
        return json.loads((root / path).read_text())

    historical = read('jobs/artifact-mcmc-power-merged-57-20260910/MERGE_MANIFEST.json')
    previous = read('docs/v18_resume_manifest.json')
    config = read('configs/artifact_mcmc_v19_failed.json')
    universe = {row['task'] for row in previous['tasks']}
    completed = {row['task']: row for row in historical['tasks']}
    reruns = set(config['datasets'][0]['task_names'])
    retained = {task for task, row in completed.items() if row['ours_reward'] == 1}
    remaining = universe - completed.keys()
    assert len(universe) == 89 and len(completed) == 57 and len(remaining) == 32
    assert remaining == set(historical['not_completed_tasks'])
    assert reruns == completed.keys() - retained
    assert not (remaining & reruns or retained & reruns or remaining & retained)
    assert retained | reruns | remaining == universe
    task_root = Path(config['datasets'][0]['path'])
    assert all((task_root / name / 'task.toml').is_file() for name in remaining)

    failed_job = str(Path(config['jobs_dir']) / config['job_name'])
    config['job_name'] = 'artifact-mcmc-power-v19-remaining-20260910'
    config['datasets'][0]['task_names'] = sorted(remaining)
    config['agents'][0]['kwargs']['api_base'] = 'http://127.0.0.1:8001/v1'
    remaining_job = str(Path(config['jobs_dir']) / config['job_name'])
    rows = []
    for task in sorted(universe):
        old = completed.get(task)
        cohort = ('retained_success' if task in retained else
                  'failure_rerun' if task in reruns else 'remaining')
        rows.append(dict(task=task, cohort=cohort,
                         selected_job=(None if task in retained else
                                       failed_job if task in reruns else remaining_job),
                         source_trial=old['source_trial'] if old else None,
                         source_reward=old['ours_reward'] if old else None,
                         endpoint=(None if task in retained else
                                   'http://127.0.0.1:8000/v1' if task in reruns else
                                   'http://127.0.0.1:8001/v1')))
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(),
                    counts=dict(Counter(row['cohort'] for row in rows)),
                    total_tasks=len(rows), tasks=rows,
                    aggregation_rule='31 retained historical successes + 26 designated failure '
                                     'reruns + 32 remaining tasks. Use designated new results '
                                     'even when failed or unscored; never select max reward across '
                                     'attempts. Until completion, report pending separately.',
                    comparison_note='This is a resumed mixed-version suite with failure-selected '
                                    'reruns, not a fresh 89-task pass@1 run.',
                    failed_job=failed_job, remaining_job=remaining_job,
                    gpu_allocation={'0,1,2,3': failed_job, '4,5,6,7': remaining_job})
    for path, data in [('configs/artifact_mcmc_v19_remaining.json', config),
                       ('docs/v19_full89_manifest.json', manifest)]:
        with (root / path).open('x') as stream:
            json.dump(data, stream, indent=2)
            stream.write('\n')
    return dict(counts=manifest['counts'], remaining_job=remaining_job,
                task_names=sorted(remaining))


if __name__ == '__main__':
    print(json.dumps(prepare(), indent=2))
