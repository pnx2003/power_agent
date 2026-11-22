"""Resume large dependency downloads into the shared complete-file cache."""
from pathlib import Path
import subprocess
from urllib.parse import urlsplit
import zipfile

import httpx

def prefetch_complete(url,cache):
    parsed=urlsplit(url)
    target=Path(cache)/'python'/Path(parsed.path).name if parsed.hostname=='files.pythonhosted.org' else Path(cache)/parsed.hostname/parsed.path.lstrip('/')
    candidates=[url.replace('http://','https://',1)]
    if parsed.hostname in {'archive.ubuntu.com','security.ubuntu.com'}:
        candidates=['https://mirrors.cloud.tencent.com'+parsed.path,'https://mirrors.aliyun.com'+parsed.path]+candidates
    size=None
    for candidate in candidates:
        try:
            with httpx.Client(proxy='http://127.0.0.1:7897',trust_env=False,timeout=30,follow_redirects=True) as client:
                response=client.head(candidate);response.raise_for_status();size=int(response.headers['content-length'])
            break
        except (httpx.HTTPError,KeyError,ValueError):continue
    if not size:return False
    if target.exists() and target.stat().st_size==size:return True
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_name(target.name+'.recovery')
    for attempt in range(6):
        candidate=candidates[attempt%len(candidates)]
        subprocess.run(['curl','--proxy','http://127.0.0.1:7897','--location','--fail',
            '--silent','--show-error','--connect-timeout','15','--max-time','120',
            '--continue-at','-','--output',str(temporary),candidate],capture_output=True,timeout=130)
        if not temporary.exists() or temporary.stat().st_size!=size:continue
        if parsed.path.endswith('.whl'):
            try:
                with zipfile.ZipFile(temporary) as archive:
                    if archive.testzip() is not None:raise zipfile.BadZipFile('Incomplete wheel')
            except zipfile.BadZipFile:temporary.unlink();continue
        temporary.replace(target)
        return True
    return False
