"""Fetch actual SFT rollouts, keeping their public cards and source paths."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import requests


ROOT = Path('data/terminal_training_trajectories_20261005')
FILES = {
    'allenai/tmax-sft': [
        'skill_tax_20260505_2.2k_combined_balanced_thinking_all/train-00000-of-00001.parquet',
        'skill_tax_20260505_2.2k_combined_balanced_thinking_only_success/train-00000-of-00001.parquet',
    ],
    'm-a-p/TerminalTraj': [f'data/train-{i:05d}-of-00002.parquet' for i in range(2)],
    'open-thoughts/OpenThoughts-Agent-SFT-100K': ['data/train-00000-of-00010.parquet'],
    'nvidia/Nemotron-Terminal-Corpus': [
        f'synthetic_tasks/skill_based/medium/{domain}/data_filtered.parquet'
        for domain in ('debugging', 'dependency_management', 'data_science', 'model_training')
    ],
}


def download(item):
    repo, filename = item
    target = ROOT/repo.replace('/', '__')/filename
    target.parent.mkdir(parents=True, exist_ok=True)
    source = f'https://huggingface.co/datasets/{repo}/resolve/main/{filename}'
    if target.exists():
        return dict(repo=repo, filename=filename, source=source,
                    bytes=target.stat().st_size, status='existing')
    session = requests.Session()
    session.trust_env = False
    partial = target.with_suffix('.download')
    try:
        with session.get(source, timeout=(20, 60), stream=True) as response:
            response.raise_for_status()
            with partial.open('wb') as output:
                for block in response.iter_content(1024*1024):
                    output.write(block)
        partial.replace(target)
        record = dict(repo=repo, filename=filename, source=source,
                      bytes=target.stat().st_size, status='downloaded')
    except requests.RequestException as error:
        record = dict(repo=repo, filename=filename, source=source,
                      status='failed', error_type=type(error).__name__)
    print(json.dumps(record), flush=True)
    return record


def main():
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
        os.environ.pop(key, None)
    with ThreadPoolExecutor(4) as pool:
        records = list(pool.map(download, [(repo, f) for repo, files in FILES.items() for f in files]))
    report = dict(at=datetime.now(timezone.utc).isoformat(), proxy_environment_unset=True,
                  scope='SFT training rollouts; complete selected shards, not evaluation solutions',
                  files=records)
    ROOT.joinpath('download_manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(files=len(records), failed=sum(r['status']=='failed' for r in records),
                          bytes=sum(r.get('bytes', 0) for r in records))), flush=True)


if __name__ == '__main__':
    main()
