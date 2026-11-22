"""Download official public RRM files, direct first then configured proxy."""
import concurrent.futures
from datetime import datetime,timezone
import json
import os
from pathlib import Path

import requests

ROOT=Path('/cpfs01/pnx/power_agent')
DEST=Path('/cpfs01/models/bunny127/Agent-RRM')
PROXY_KEYS=['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']


def main():
    saved={k:os.environ[k] for k in PROXY_KEYS if k in os.environ}
    direct=requests.Session();direct.trust_env=False
    response=direct.get('https://huggingface.co/api/models/bunny127/Agent-RRM?blobs=true',timeout=30)
    response.raise_for_status()
    files=[dict(name=f['rfilename'],size=f['size']) for f in response.json()['siblings']
        if not f['rfilename'].startswith('.')]
    DEST.mkdir(parents=True,exist_ok=True)
    def download(file):
        name,size=file['name'],file['size'];path=DEST/name
        if path.exists() and path.stat().st_size==size:return dict(name=name,size=size,status='existing')
        part=path.with_suffix(path.suffix+'.part')
        for proxy in [False,True]:
            session=requests.Session();session.trust_env=proxy
            offset=part.stat().st_size if part.exists() else 0
            try:
                reply=session.get('https://huggingface.co/bunny127/Agent-RRM/resolve/main/'+name,
                    headers={'Range':f'bytes={offset}-'} if offset else {},stream=True,timeout=(20,120))
                reply.raise_for_status()
                resume=offset>0 and reply.status_code==206
                with part.open('ab' if resume else 'wb') as out:
                    for chunk in reply.iter_content(8*1024*1024):out.write(chunk)
                assert part.stat().st_size==size
                part.replace(path)
                print(json.dumps(dict(event='downloaded',name=name,bytes=size,proxy=proxy)),flush=True)
                return dict(name=name,size=size,status='downloaded',proxy=proxy)
            except Exception as error:
                print(json.dumps(dict(event='download_failed',name=name,proxy=proxy,error_type=type(error).__name__)),flush=True)
        raise RuntimeError('download failed for '+name)
    small=[f for f in files if not f['name'].endswith('.safetensors')]
    weights=[f for f in files if f['name'].endswith('.safetensors')]
    results=[download(f) for f in small]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:results.extend(pool.map(download,weights))
    out=dict(at=datetime.now(timezone.utc).isoformat(),model='bunny127/Agent-RRM',directory=str(DEST),
        passed=True,total_bytes=sum(f['size'] for f in files),files=results,
        source='https://huggingface.co/bunny127/Agent-RRM',validation='Expected official file sizes; model load still pending.',
        configured_proxy_available=bool(saved))
    (ROOT/'artifacts/public_agent_rrm_download_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(passed=True,directory=str(DEST),total_bytes=out['total_bytes'])),flush=True)


if __name__=='__main__':main()
