"""Merge the requested Qwen3.6 archives, retaining all attempts and provenance."""

import hashlib
import json
import os
import shutil
from pathlib import Path

from scripts.consolidate_qwen35_tb21 import valid_result

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / 'jobs'
OLD = JOBS / 'exact-token-trajectory-v57-v64-valid-consolidated-20260926'
NEW = JOBS / 'exact-token-v65-uniform-remote147-mirror-20260926'
DEST = JOBS / 'tb21-qwen36-v57-v65-valid-merged-20260929'


def copy_tree(source, target):
    if not target.exists():
        shutil.copytree(source, target, copy_function=os.link, symlinks=True)


def merge():
    prior = json.loads((OLD / 'selection_manifest.json').read_text())
    selected = {row['task']: dict(row, source_archive=OLD.name)
                for row in prior['selected']}
    latest_rewards = {task: row['reward'] for task, row in selected.items()}
    attempts = list(prior['attempts'])
    replacements = []
    for path in sorted(NEW.glob('*/result.json')):
        checked = valid_result(path)
        if checked is None:
            continue
        task, reward = checked
        if task in selected:
            replacements.append({'task': task, 'old_reward': selected[task]['reward'],
                                 'new_reward': reward})
        row = dict(task=task, reward=reward, source_job=NEW.name,
                   source_archive=NEW.name, trial=path.parent.name)
        latest_rewards[task] = reward
        if task not in selected or reward >= selected[task]['reward']:
            selected[task] = row
        attempts.append(row)
    DEST.mkdir(exist_ok=True)
    previous_manifest = DEST / 'selection_manifest.json'
    previous = (json.loads(previous_manifest.read_text())
                if previous_manifest.exists() else {'selected': []})
    desired_trials = {row['trial'] for row in selected.values()}
    for row in previous['selected']:
        if row['trial'] in desired_trials:
            continue
        source = DEST / row['trial']
        if source.exists():
            if valid_result(source / 'result.json') != (row['task'], row['reward']):
                raise RuntimeError('Previous selection changed; refusing to move it')
            retained = DEST / '_previous_selection' / row['trial']
            retained.parent.mkdir(exist_ok=True)
            source.rename(retained)
    if (OLD / '_valid_attempts').is_dir():
        copy_tree(OLD / '_valid_attempts', DEST / '_valid_attempts')
    copy_tree(OLD / '_source_job_metadata', DEST / '_source_job_metadata')
    metadata = DEST / '_source_job_metadata' / NEW.name
    metadata.mkdir(exist_ok=True)
    for filename in ('config.json', 'job.log', 'lock.json', 'result.json',
                     'selection_manifest.json'):
        target = metadata / filename
        source = NEW / filename
        if source.is_file() and not target.exists():
            shutil.copy2(source, target)
    for row in attempts:
        if row.get('source_archive') == NEW.name:
            copy_tree(NEW / row['trial'], DEST / '_valid_attempts' / NEW.name / row['trial'])
    for row in selected.values():
        source = JOBS / row['source_archive'] / row['trial']
        copy_tree(source, DEST / row['trial'])
        result = DEST / row['trial'] / 'result.json'
        if valid_result(result) != (row['task'], row['reward']):
            raise RuntimeError(f'Merged trial failed validation: {row["task"]}')
        row['result_sha256'] = hashlib.sha256(result.read_bytes()).hexdigest()
    rows = [selected[key] for key in sorted(selected)]
    actual = {p.parent.name for p in DEST.glob('*/result.json')}
    if actual != {row['trial'] for row in rows}:
        raise RuntimeError('Unexpected top-level trials in merged directory')
    manifest = dict(
        selection_rule='User-requested historical best valid score per task; prefer newer source on ties',
        sources=[OLD.name, NEW.name], unique_tasks=len(rows), valid_attempts=len(attempts),
        passed_tasks=sum(row['reward'] == 1 for row in rows), selected=rows,
        latest_valid_passed_tasks=sum(reward == 1 for reward in latest_rewards.values()),
        successful_attempts=sum(row['reward'] == 1 for row in attempts),
        ever_passed_tasks=len({row['task'] for row in attempts if row['reward'] == 1}),
        count_definitions={
            'passed_tasks': 'Unique tasks passing at least once; user-requested historical-best selection',
            'latest_valid_passed_tasks': 'Unique tasks passing if only latest valid source is selected',
            'successful_attempts': 'Passing attempts, including repeated tasks',
            'ever_passed_tasks': 'Unique tasks passing in at least one retained attempt; best-of-history',
        },
        attempts=attempts, replacements=replacements,
        notes='Historical v57-v65 aggregate, not a homogeneous single-setting experiment. '
              'Trial configs and source metadata retain original budgets and cut kernels.')
    temporary = DEST / '.selection_manifest.tmp'
    temporary.write_text(json.dumps(manifest, indent=2) + '\n')
    temporary.replace(DEST / 'selection_manifest.json')
    print(json.dumps({k: manifest[k] for k in ('unique_tasks', 'valid_attempts',
                                             'passed_tasks', 'successful_attempts',
                                             'ever_passed_tasks', 'replacements')}, indent=2))
    return manifest


if __name__ == '__main__':
    merge()
