"""Keep scored v57-v64 trials in one archive, then remove stopped source jobs."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil


ROOT = Path('/cpfs01/pnx/power_agent/jobs')
DEST = ROOT / 'exact-token-trajectory-v57-v64-valid-consolidated-20260926'
SOURCES = (
    'exact-token-trajectory-v57-v61-valid-merged-20260924',
    'exact-token-trajectory-v58-mh4-local-tp8-refill-20260924',
    'exact-token-trajectory-v59-disk-guard-two-20260924',
    'exact-token-trajectory-v60-disk-guard-pending-20260924',
    'exact-token-trajectory-v61-disk-guard-interrupted-20260924',
    'exact-token-v63-uniform-remote147-pilot-20260926',
    'exact-token-v63-mixture-remote147-pilot-20260926',
    'exact-token-v63-uniform-remote147-pilot-20260926-setup-failed',
    'exact-token-v63-mixture-remote147-pilot-20260926-setup-failed',
    'exact-token-v64-uniform-remote147-unlimited-20260926',
    'exact-token-v64-mixture-remote147-unlimited-20260926',
)


def scored(path: Path):
    result = json.loads(path.read_text())
    reward = ((result.get('verifier_result') or {}).get('rewards') or {}).get('reward')
    name = str(result.get('task_name') or '').rsplit('/', 1)[-1]
    if (result.get('exception_info') is not None or not name
            or isinstance(reward, bool) or not isinstance(reward, (int, float))
            or not math.isfinite(reward)):
        return None
    return name, float(reward)


def collect():
    rows = []
    for source in SOURCES:
        for path in sorted((ROOT / source).glob('*/result.json')):
            checked = scored(path)
            if checked:
                rows.append({'task': checked[0], 'reward': checked[1],
                             'source_job': source, 'trial': path.parent.name,
                             'source_result': path})
    return rows


def link_tree(source: Path, target: Path):
    if target.exists():
        raise RuntimeError(f'Archive path already exists: {target}')
    shutil.copytree(source, target, copy_function=os.link, symlinks=True)


def consolidate():
    if DEST.exists():
        raise RuntimeError(f'Archive already exists: {DEST}')
    rows = collect()
    chosen = {}
    for row in rows:
        chosen[row['task']] = row
    DEST.mkdir()
    attempts = DEST / '_valid_attempts'
    metadata = DEST / '_source_job_metadata'
    attempts.mkdir()
    metadata.mkdir()
    original_metadata = ROOT / SOURCES[0] / 'source_job_metadata'
    if original_metadata.exists():
        link_tree(original_metadata, metadata / 'v57-v61')
    for source in SOURCES[1:]:
        folder = metadata / source
        folder.mkdir()
        for filename in ('config.json', 'job.log'):
            path = ROOT / source / filename
            if path.is_file():
                os.link(path, folder / filename)
    for row in rows:
        link_tree(row['source_result'].parent,
                  attempts / row['source_job'] / row['trial'])
    for row in chosen.values():
        target = DEST / row['trial']
        link_tree(row['source_result'].parent, target)
        if scored(target / 'result.json') != (row['task'], row['reward']):
            raise RuntimeError(f'Archive result changed: {row["task"]}')
    manifest = {
        'selection_rule': 'latest scored source job per task; no score-based selection',
        'unique_tasks': len(chosen),
        'valid_attempts': len(rows),
        'passed_tasks': sum(row['reward'] > 0 for row in chosen.values()),
        'sources': list(SOURCES),
        'selected': [{k: row[k] for k in ('task', 'reward', 'source_job', 'trial')}
                     for row in sorted(chosen.values(), key=lambda x: x['task'])],
        'attempts': [{k: row[k] for k in ('task', 'reward', 'source_job', 'trial')}
                     for row in rows],
    }
    (DEST / 'selection_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def prune():
    manifest = json.loads((DEST / 'selection_manifest.json').read_text())
    if manifest['sources'] != list(SOURCES):
        raise RuntimeError('Archive source list changed')
    for row in manifest['attempts']:
        path = DEST / '_valid_attempts' / row['source_job'] / row['trial'] / 'result.json'
        if scored(path) != (row['task'], row['reward']):
            raise RuntimeError(f'Archived attempt missing: {path}')
    for row in manifest['selected']:
        path = DEST / row['trial'] / 'result.json'
        if scored(path) != (row['task'], row['reward']):
            raise RuntimeError(f'Archived selection missing: {path}')
    for name in SOURCES:
        source = ROOT / name
        if source.is_dir():
            shutil.rmtree(source)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prune', action='store_true')
    args = parser.parse_args()
    result = prune() if args.prune else consolidate()
    print(json.dumps({key: result[key] for key in ('unique_tasks', 'valid_attempts', 'passed_tasks')}))
