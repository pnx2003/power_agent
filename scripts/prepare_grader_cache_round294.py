"""Prepare pinned verifier dependencies and public MNIST data; zero model calls."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import gzip
import json
import os
from pathlib import Path
import subprocess
import time
import httpx

ROOT=Path('/cpfs01/pnx/power_agent');DEST=ROOT/'artifacts/grader_cache_round294_20261018'
UV='/cpfs01/pnx/terminal-bench-2-1/pnx/cache/uv-x86_64-unknown-linux-gnu/uv'
PYTHON='/cpfs01/pnx/terminal-bench-2-1/pnx/cache/cpython-3.13.9-linux-x86_64-gnu/bin/python3.13'


def save(name,data):
    path=DEST/name;temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)


def mnist(name):
    directory=DEST/'mnist/MNIST/raw';directory.mkdir(parents=True,exist_ok=True)
    source='https://storage.googleapis.com/cvdf-datasets/mnist/'+name
    target=directory/name;started=time.monotonic()
    try:
        plain=target.with_suffix('')
        if target.exists() and plain.exists():
            with gzip.open(target,'rb') as stream:contents=stream.read()
            if len(contents)==plain.stat().st_size:
                return dict(file=name,complete=True,reused=True,source='existing public MNIST cache',compressed_bytes=target.stat().st_size,uncompressed_bytes=len(contents))
        with httpx.Client(timeout=120.,follow_redirects=True) as client:
            with client.stream('GET',source) as response:
                response.raise_for_status()
                with target.open('wb') as stream:
                    for chunk in response.iter_bytes():stream.write(chunk)
        with gzip.open(target,'rb') as src,plain.open('wb') as dest:
            while block:=src.read(1024*1024):dest.write(block)
        return dict(file=name,complete=True,source=source,compressed_bytes=target.stat().st_size,
            uncompressed_bytes=plain.stat().st_size,seconds=time.monotonic()-started)
    except Exception as error:return dict(file=name,complete=False,error=repr(error),seconds=time.monotonic()-started)


def dependencies():
    command=[UV,'tool','run','--cache-dir',str(DEST/'uv-cache'),'--index-url','https://pypi.org/simple',
        '-p',PYTHON,'-w','pytest==8.4.1','-w','pytest-json-ctrf==0.3.5','-w','datasets==3.6.0','-w','tqdm==4.67.1','pytest','--version']
    command[command.index('--index-url')+1]='https://mirrors.aliyun.com/pypi/simple'
    started=time.monotonic()
    try:
        with (DEST/'dependencies.log').open('ab') as log:
            done=subprocess.run(command,stdout=log,stderr=log,timeout=1200,env=dict(os.environ,UV_HTTP_TIMEOUT='120'))
        return dict(complete=done.returncode==0,returncode=done.returncode,seconds=time.monotonic()-started,
            source_index='https://mirrors.aliyun.com/pypi/simple',original_explicit_package_pins=True,cache=str(DEST/'uv-cache'))
    except Exception as error:return dict(complete=False,error=repr(error),seconds=time.monotonic()-started)


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    assert not (DEST/'registration.json').exists(),'Preserve registered cache preparation'
    save('registration.json',dict(at=datetime.now(timezone.utc).isoformat(),model_calls=0,verifier_executions=0,
        task_assertions_changed=False,scope='Only public MNIST bytes and original pinned test dependencies. Cache must be injected after agent execution; not visible as new task hints. No new task scores inferred.'))
    names=['train-images-idx3-ubyte.gz','train-labels-idx1-ubyte.gz','t10k-images-idx3-ubyte.gz','t10k-labels-idx1-ubyte.gz']
    with ThreadPoolExecutor(max_workers=5) as pool:
        dep=pool.submit(dependencies);files=list(pool.map(mnist,names));save('mnist.json',dict(files=files,complete=all(r['complete'] for r in files)))
        dependencies_result=dep.result()
    save('result.json',dict(at=datetime.now(timezone.utc).isoformat(),dependencies=dependencies_result,mnist=files,model_calls=0,
        complete=dependencies_result['complete'] and all(r['complete'] for r in files)))


if __name__=='__main__':main()
