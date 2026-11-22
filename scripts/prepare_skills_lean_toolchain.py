"""Cache the unchanged public release pinned by the original Lean task."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request

CACHE = Path('/cpfs01/pnx/power_agent/artifacts/skills_lean_fixed_toolchain_cache_20261012')
TAG = 'nightly-2023-06-20'
ASSET = 'lean-4.0.0-nightly-2023-06-20-linux.zip'


def prepare():
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(key, None)
    CACHE.mkdir(parents=True, exist_ok=True)
    record = CACHE/'cache.json'
    if record.exists():
        result = json.loads(record.read_text())
        if Path(result['toolchain_dir']).is_dir():
            return result
    started = time.monotonic()
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    endpoint = 'https://api.github.com/repos/leanprover/lean4-nightly/releases/tags/'+TAG
    with direct.open(urllib.request.Request(endpoint, headers={'User-Agent':'skills-original-public-dependency-cache'}), timeout=30) as response:
        release = json.load(response)
    asset = next(a for a in release['assets'] if a['name']==ASSET)
    target = CACHE/ASSET
    fallback = False
    for attempt in range(3):
        if target.exists() and target.stat().st_size==asset['size']:
            break
        offset = target.stat().st_size if target.exists() else 0
        headers = {'Range':f'bytes={offset}-'} if offset else {}
        opener = direct if not fallback else urllib.request.build_opener(urllib.request.ProxyHandler({'https':'http://127.0.0.1:7897'}))
        try:
            with opener.open(urllib.request.Request(asset['browser_download_url'], headers=headers), timeout=30) as response:
                append = bool(offset and response.status==206)
                if append and not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                    raise OSError('Pinned public toolchain resume offset mismatch')
                with target.open('ab' if append else 'wb') as stream:
                    shutil.copyfileobj(response, stream, 1024*1024)
            if target.stat().st_size != asset['size']:
                raise OSError('Pinned public toolchain asset short read')
        except OSError:
            if attempt==2:
                raise
            fallback = True
    assert target.stat().st_size==asset['size']
    extracted = CACHE/'extracted'
    extracted.mkdir(exist_ok=True)
    subprocess.run(['unzip','-q','-o',str(target),'-d',str(extracted)], check=True, timeout=120)
    toolchain = extracted/ASSET.removesuffix('-linux.zip')
    # Public Lean release archives use the platform in their top directory.
    if not toolchain.is_dir():
        toolchain = extracted/ASSET.removesuffix('.zip')
    version = subprocess.run([str(toolchain/'bin/lean'),'--version'], text=True, capture_output=True, timeout=30)
    lake = subprocess.run([str(toolchain/'bin/lake'),'--version'], text=True, capture_output=True, timeout=30)
    assert version.returncode==0 and lake.returncode==0 and TAG in version.stdout
    result = dict(at=datetime.now(timezone.utc).isoformat(), phase='ready', release_tag=release['tag_name'],
                  public_asset=ASSET, archive=str(target), archive_bytes=asset['size'],
                  toolchain_dir=str(toolchain), local_lean_version=version.stdout.strip(),
                  local_lake_version=lake.stdout.strip(), proxies_unset_before_direct_download=True,
                  explicit_proxy_fallback='http://127.0.0.1:7897' if fallback else None,
                  elapsed_seconds=time.monotonic()-started, public_release_modified=False,
                  actor_calls=0, model_calls=0, VM_calls=0)
    record.write_text(json.dumps(result, indent=2)+'\n')
    return result


if __name__=='__main__':
    print(json.dumps(prepare()))
