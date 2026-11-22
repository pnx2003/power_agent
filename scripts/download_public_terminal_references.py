"""Download public trajectory examples without proxies or benchmark reruns."""

import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import requests


ROOT = Path('data/public_terminal_references_20261005')
DATASET = 'openguardrails/terminal-bench-2.1-deepseek-v4-flash-trajectories'


def get(url):
    session = requests.Session()
    session.trust_env = False
    response = session.get(url, timeout=60)
    response.raise_for_status()
    return response


def download_deepseek():
    index = json.loads((ROOT/'openguardrails/file_index.json').read_text())
    paths = [p for p in index['files'] if p.startswith('trajectories/terminus2/')
             and (p.endswith('/result.json') or p.endswith('/agent/trajectory.json'))]

    def download(path):
        target = ROOT/'openguardrails'/path
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            return dict(path=path, bytes=target.stat().st_size, status='existing')
        try:
            r = get(f'https://huggingface.co/datasets/{DATASET}/resolve/main/{path}')
            if path.endswith('/result.json'):
                source = r.json()
                usage = source.get('agent_result') or {}
                compact = dict(task_name=source['task_name'], trial_name=source['trial_name'],
                    verifier_result=source.get('verifier_result'),
                    exception_type=(source.get('exception_info') or {}).get('exception_type'),
                    n_output_tokens=usage.get('n_output_tokens'),
                    n_input_tokens=usage.get('n_input_tokens'))
                target.write_text(json.dumps(compact, indent=2)+'\n')
            else:
                target.write_bytes(r.content)
            return dict(path=path, bytes=target.stat().st_size, status='downloaded')
        except requests.RequestException as error:
            return dict(path=path, status='failed', error=type(error).__name__)

    records = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for record in pool.map(download, paths):
            records.append(record)
            if len(records)%20 == 0:
                print(json.dumps(dict(source=DATASET, processed=len(records), total=len(paths))), flush=True)
    return records


def download_tmax_examples():
    index = json.loads((ROOT/'tmax_eval_file_index.json').read_text())
    requested = {'bn-fit-modify', 'compile-compcert', 'financial-document-processor',
                 'portfolio-optimization', 'filter-js-from-html', 'rstan-to-pystan'}
    paths = [x['path'] for x in index['files']
             if x['path'].startswith('evaluation_assets/daytona/tmax-27b/')
             and x['path'].endswith('/verifier/reward.txt')
             and x['path'].split('/')[4].split('__')[0] in requested]
    examples = []
    successful_tasks = set()
    for path in paths:
        task = path.split('/')[4].split('__')[0]
        if task in successful_tasks:
            continue
        try:
            def content(p):
                response = get('https://api.github.com/repos/hamishivi/tmax/contents/'+p+'?ref=master')
                return base64.b64decode(response.json()['content'])
            reward = float(content(path).decode().strip())
            if reward != 1:
                continue
            trajectory_path = path.rsplit('/verifier/',1)[0]+'/agent/trajectory.json'
            target = ROOT/'tmax'/trajectory_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content(trajectory_path))
            examples.append(dict(task=task, model='tmax-27b', benchmark='terminal-bench-2.0',
                reported_reward=reward, trajectory=str(target), source_path=trajectory_path))
            successful_tasks.add(task)
            print(json.dumps(dict(source='tmax', task=task, reported_reward=reward)), flush=True)
        except (requests.RequestException, KeyError) as error:
            examples.append(dict(task=task, status='failed', error=type(error).__name__))
    return examples


def main():
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(key, None)
    report = dict(at=datetime.now(timezone.utc).isoformat(), proxy_environment_unset=True,
                  deepseek=download_deepseek(), tmax=download_tmax_examples(),
                  t1_access='Public-card search result found; direct and mirror HTTP401, no files downloaded',
                  scope='Public reported rewards, not locally reverified; no model training or ongoing-job changes')
    (ROOT/'download_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(deepseek_files=len(report['deepseek']),
        deepseek_failed=sum(r['status']=='failed' for r in report['deepseek']),
        tmax_successes=sum(r.get('reported_reward')==1 for r in report['tmax']))),flush=True)


if __name__=='__main__':
    main()
