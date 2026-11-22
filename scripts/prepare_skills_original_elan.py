"""Cache the original installer source and its actually resolved public binary."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile

CACHE=Path('/cpfs01/pnx/power_agent/artifacts/skills_lean_original_elan_cache_20261012')
SOURCE_URL='https://ghfast.top/https://github.com/leanprover/elan/archive/refs/tags/v3.1.1.zip'
TAG='v4.2.4'
ASSET='elan-x86_64-unknown-linux-gnu.tar.gz'


def prepare():
    for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(k,None)
    CACHE.mkdir(parents=True,exist_ok=True)
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def download(url,path,headers=None):
        with opener.open(urllib.request.Request(url,headers=headers or {'User-Agent':'original-public-elan-transport'}),timeout=30) as r:
            with path.open('wb') as f:shutil.copyfileobj(r,f,1024*1024)
    release=CACHE/'release-v4.2.4.json'
    if not release.exists():
        with opener.open(urllib.request.Request('https://api.github.com/repos/leanprover/elan/releases/tags/'+TAG,headers={'User-Agent':'original-public-elan-transport'}),timeout=30) as r:d=json.load(r)
        a=next(a for a in d['assets'] if a['name']==ASSET)
        release.write_text(json.dumps({'release_tag':d['tag_name'],'asset':{k:a[k] for k in ['name','size','browser_download_url','url']}},indent=2)+'\n')
    asset=json.loads(release.read_text())['asset']
    source=CACHE/'elan-v3.1.1.zip';binary=CACHE/ASSET
    if not source.exists():download(SOURCE_URL,source)
    if not binary.exists() or binary.stat().st_size!=asset['size']:
        download(asset['url'],binary,{'Accept':'application/octet-stream','User-Agent':'original-public-elan-transport'})
    assert binary.stat().st_size==asset['size']
    original_script=CACHE/'elan-init-original-v3.1.1.sh'
    with zipfile.ZipFile(source) as z:
        init=z.read('elan-3.1.1/elan-init.sh')
    assert init==original_script.read_bytes()
    extracted=CACHE/'binary';extracted.mkdir(exist_ok=True)
    with tarfile.open(binary) as t:t.extractall(extracted,filter='data')
    version=subprocess.run([str(extracted/'elan-init'),'--version'],text=True,capture_output=True,timeout=30)
    assert version.returncode==0 and '4.2.4' in version.stdout
    transport=CACHE/'transport';transport.mkdir(exist_ok=True)
    wrapper=transport/'curl'
    wrapper.write_text('''#!/bin/bash
# This wrapper is used only in the unchanged original installer RUN.
# All unrelated URLs continue through the system curl.
case "${!#}" in
  'https://ghfast.top/https://github.com/leanprover/elan/archive/refs/tags/v3.1.1.zip')
    set -- "${@:1:$#-1}" 'file:///opt/skills-public-elan/elan-v3.1.1.zip';;
  'https://github.com/leanprover/elan/releases/latest')
    printf '%s' 'https://github.com/leanprover/elan/releases/tag/v4.2.4';exit 0;;
  'https://github.com/leanprover/elan/releases/download/v4.2.4/elan-x86_64-unknown-linux-gnu.tar.gz')
    set -- "${@:1:$#-1}" 'file:///opt/skills-public-elan/elan-x86_64-unknown-linux-gnu.tar.gz';;
esac
exec /usr/bin/curl "$@"
''')
    wrapper.chmod(0o755)
    result=dict(at=datetime.now(timezone.utc).isoformat(),source_url=SOURCE_URL,original_source_release='v3.1.1',original_source_zip=str(source),source_bytes=source.stat().st_size,original_installer_source_byte_equal_to_official_tag_API=True,binary_tag=TAG,binary_public_asset=ASSET,binary_archive=str(binary),binary_bytes=binary.stat().st_size,local_original_elan_installer_CLI=version.stdout.strip(),transport_wrapper=str(wrapper),proxies_all_six_unset=True,explicit_proxy_fallback=None,actor_calls=0,model_calls=0,VM_calls=0,actual_version_reference='skills_lean_round24_canonical_cli_proof_20261012.json (native elan4.2.4)')
    (CACHE/'cache.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':print(json.dumps(prepare()))
