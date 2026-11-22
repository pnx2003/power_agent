"""Merge the retained TB2.1 cohort and freeze an explicitly requested failure rerun."""

import argparse
import csv
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text())


def outcome(trial):
    result = read_json(trial / 'result.json')
    reward = ((result.get('verifier_result') or {}).get('rewards') or {}).get('reward')
    exception = (result.get('exception_info') or {}).get('exception_type')
    return reward, exception


def select_completed(manifest):
    rows = {}
    for entry in manifest['tasks']:
        if entry['cohort'] == 'retained':
            source = Path(entry['source_trial'])
            rows[entry['task']] = dict(task=entry['task'], source_trial=str(source),
                                       cohort='historical_retained')
    job = Path(manifest['rerun_job'])
    selected = set(read_json(job / 'config.json')['datasets'][0]['task_names'])
    for path in sorted(job.glob('*/result.json')):
        task = path.parent.name.split('__')[0]
        if task not in selected or not read_json(path).get('finished_at'):
            continue
        if task in rows:
            raise ValueError(f'Multiple authoritative completed results for {task}')
        rows[task] = dict(task=task, source_trial=str(path.parent), cohort='v18_completed')
    return [rows[task] for task in sorted(rows)]


def prepare(manifest_path, merged, baseline, config_path, rerun_manifest_path, job_name):
    manifest = read_json(manifest_path)
    rows = select_completed(manifest)
    baseline_trials = {}
    for path in baseline.glob('*/result.json'):
        task = path.parent.name.split('__')[0]
        if task in baseline_trials:
            raise ValueError(f'Multiple full2 results for {task}')
        baseline_trials[task] = path.parent
    for row in rows:
        source = Path(row['source_trial'])
        row['ours_reward'], row['ours_exception'] = outcome(source)
        row['full2_trial'] = str(baseline_trials[row['task']])
        row['full2_reward'], row['full2_exception'] = outcome(baseline_trials[row['task']])
        row['merged_trial'] = str(merged / source.name)
        row['rerun'] = row['ours_reward'] != 1.0
    counts = dict(tasks=len(rows),
                  ours_success=sum(r['ours_reward'] == 1 for r in rows),
                  ours_failure=sum(r['ours_reward'] == 0 for r in rows),
                  ours_unscored=sum(r['ours_reward'] is None for r in rows),
                  full2_success=sum(r['full2_reward'] == 1 for r in rows),
                  full2_failure=sum(r['full2_reward'] == 0 for r in rows),
                  full2_unscored=sum(r['full2_reward'] is None for r in rows))
    report = dict(created_at=datetime.now(timezone.utc).isoformat(),
                  merged_root=str(merged), baseline=str(baseline), source_manifest=str(manifest_path),
                  counts=counts, cohorts=dict(Counter(r['cohort'] for r in rows)),
                  not_completed_tasks=sorted({r['task'] for r in manifest['tasks']}
                                             - {r['task'] for r in rows}),
                  baseline_caveats={'caffe-cifar-10':
                      'Historical full2 reward retained; trajectory trains/tests on synthetic '
                      'label-pattern images instead of the required real CIFAR-10 data.'},
                  selection_rule='Manifest-retained historical results plus completed v18 results; '
                                 'one authoritative trial per task, never max reward across versions.',
                  tasks=rows)
    config = read_json(Path(manifest['rerun_job']) / 'config.json')
    config['job_name'] = job_name
    config['datasets'][0]['task_names'] = [r['task'] for r in rows if r['rerun']]
    # This run isolates the error-publication fix. All sampling and model settings
    # come unchanged from the frozen v18 job configuration.
    config['environment']['kwargs']['score_before_artifact_collection'] = True
    config['artifacts'] = []
    rerun_manifest = dict(
        created_at=report['created_at'], merged_root=str(merged),
        rerun_job=str(Path(config['jobs_dir']) / job_name),
        counts=dict(retained_success=counts['ours_success'],
                    rerun_scored_failure=counts['ours_failure'],
                    rerun_unscored=counts['ours_unscored']),
        selection_rule='User-requested rerun of every reward-0 or unscored task in the '
                       'completed cohort. Incomplete tasks are listed separately, not silently included.',
        aggregation_rule='Keep the frozen pre-rerun comparison. For the updated cohort, replace '
                         'each selected task with its rerun result even if it is worse or unscored; '
                         'retain the other source results. Report this as a failure-selected rerun, '
                         'not a fresh full-suite pass@1 measurement.',
        tasks=[dict(r, cohort='failure_rerun' if r['rerun'] else 'retained_success') for r in rows],
    )
    # A separate snapshot preserves both original jobs and the earlier 46-task merge.
    if merged.exists() or config_path.exists() or rerun_manifest_path.exists():
        raise FileExistsError('Choose new output paths; frozen results/configs are not overwritten')
    merged.mkdir(parents=True)
    for row in rows:
        shutil.copytree(row['source_trial'], row['merged_trial'], symlinks=True)
    (merged / 'MERGE_MANIFEST.json').write_text(json.dumps(report, indent=2) + '\n')
    with (merged / 'comparison_full2.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = [f'# TB2.1 completed cohort: {len(rows)} tasks', '',
               '| Outcome | Ours | full2 |', '| --- | ---: | ---: |',
               f"| Success | {counts['ours_success']} | {counts['full2_success']} |",
               f"| Scored failure | {counts['ours_failure']} | {counts['full2_failure']} |",
               f"| Unscored | {counts['ours_unscored']} | {counts['full2_unscored']} |", '',
               report['selection_rule'], '',
               f"Unfinished tasks outside this completed cohort: {len(report['not_completed_tasks'])}.", '',
               'Full2 Caffe caveat: ' + report['baseline_caveats']['caffe-cifar-10'], '',
               'The failure rerun is selected using our historical outcomes; its gains do not '
               'by themselves establish a sampler improvement.', '']
    (merged / 'COMPARISON.md').write_text('\n'.join(summary))
    for path, data in [(config_path, config), (rerun_manifest_path, rerun_manifest)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + '\n')
    return dict(counts=counts, merged=str(merged), rerun_job=rerun_manifest['rerun_job'],
                rerun_tasks=config['datasets'][0]['task_names'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'docs/v18_resume_manifest.json')
    parser.add_argument('--merged', type=Path,
                        default=ROOT / 'jobs/artifact-mcmc-power-merged-57-20260910')
    parser.add_argument('--baseline', type=Path,
                        default=Path('/cpfs01/pnx/terminal-bench-2-1/jobs/tb-2-1-qwen-full2'))
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/artifact_mcmc_v19_failed.json')
    parser.add_argument('--rerun-manifest', type=Path, default=ROOT / 'docs/v19_failed_manifest.json')
    parser.add_argument('--job-name', default='artifact-mcmc-power-v19-failed-20260910')
    args = parser.parse_args()
    print(json.dumps(prepare(args.manifest, args.merged, args.baseline, args.config,
                             args.rerun_manifest, args.job_name), indent=2))


if __name__ == '__main__':
    main()
