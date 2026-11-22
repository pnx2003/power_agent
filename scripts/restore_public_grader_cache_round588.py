"""Restore original public data and dependency caches; never execute task tests."""
import json
import os
from pathlib import Path
import posixpath
import subprocess
import tarfile
import time

R=Path('/cpfs01/pnx/power_agent')
D=R/'artifacts/infrastructure_repair_round588_20261113/public_grader'


def main():
    from scripts import prepare_grader_cache_round294 as original
    original.DEST=D
    if not (D/'result.json').exists() or not json.loads((D/'result.json').read_text()).get('complete'):
        if (D/'registration.json').exists():
            (D/'registration.json').rename(D/f'previous_registration_{time.time_ns()}.json')
        original.main()
    result=json.loads((D/'result.json').read_text())
    if not result['complete']:raise RuntimeError('Original public grader cache preparation did not finish')
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    env.update(UV_HTTP_TIMEOUT='300', UV_HTTP_RETRIES='3')
    args=[original.UV,'tool','run','--cache-dir',str(D/'uv-cache'),
        '--index','https://mirrors.aliyun.com/pypi/simple','--index-url','https://download.pytorch.org/whl/cpu','--index-strategy','unsafe-best-match',
        '-p',original.PYTHON]
    for package in ['torch==2.7.1+cpu','torchvision==0.22.1+cpu','numpy==2.3.1','opencv-python==4.11.0.86','pytest==8.4.1','pytest-json-ctrf==0.3.5']:
        args+=['-w',package]
    args+=['pytest','--version']
    with (D/'cpu_dependencies.log').open('ab') as log:
        subprocess.run(args,env=env,stdout=log,stderr=log,timeout=1800,check=True)
        subprocess.run(args[:3]+['--offline']+args[3:],env=env,stdout=log,stderr=log,timeout=180,check=True)
    target=R/'artifacts/hybrid_missing_refill_round302_20261018/grader-cache.tar.gz'
    target.parent.mkdir(exist_ok=True);partial=target.with_suffix('.partial588')
    cache=D/'uv-cache'
    def links(info):
        if info.issym() and info.linkname.startswith(str(cache)+'/'):
            info.linkname=posixpath.relpath('root/.cache/uv/'+info.linkname[len(str(cache))+1:],posixpath.dirname(info.name))
        return info
    with tarfile.open(partial,'w:gz',compresslevel=1) as tar:
        tar.add(cache,arcname='root/.cache/uv',filter=links)
        tar.add(D/'mnist/MNIST',arcname='app/data/MNIST')
    partial.replace(target)
    (D/'ready.json').write_text(json.dumps(dict(at=time.time(),archive=str(target),bytes=target.stat().st_size,
        offline_validated=True,model_calls=0,task_tests_executed=False),indent=2))


if __name__=='__main__':main()
