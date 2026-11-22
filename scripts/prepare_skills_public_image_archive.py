"""Export the unchanged public amd64 canary image for native Docker load."""
import concurrent.futures
from datetime import datetime,timezone
import gzip
import json
from pathlib import Path
import shutil
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT=Path('/cpfs01/pnx/power_agent')
CACHE=ROOT/'artifacts/skills_public_image_cache_20261011'
TAG='crystallographic-wyckoff-position-analysis-v1.1'
IMAGE='ghcr.io/pnx2003/skillsbench:'+TAG


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None


def read_public_json(opener,request):
    """Bounded retry for observed transient TLS failures in registry metadata."""
    for attempt in range(3):
        try:
            with opener.open(request,timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in (429,500,502,503,504) or attempt==2:raise
        except (OSError,urllib.error.URLError,json.JSONDecodeError):
            if attempt==2:raise
        time.sleep(attempt+1)


def prepare_archive(image=IMAGE,cache_root=CACHE,proxy_url=None):
    tag=image.removeprefix('ghcr.io/pnx2003/skillsbench:')
    cache=Path(cache_root)/tag
    metadata=cache/'archive.json'
    if metadata.exists():return json.loads(metadata.read_text())
    started=time.monotonic();cache.mkdir(parents=True,exist_ok=True)
    proxy=urllib.request.ProxyHandler({'https':proxy_url,'http':proxy_url}) if proxy_url else urllib.request.ProxyHandler()
    opener=urllib.request.build_opener(proxy,NoRedirect())
    scope=urllib.parse.urlencode(dict(service='ghcr.io',scope='repository:pnx2003/skillsbench:pull'))
    token=read_public_json(opener,'https://ghcr.io/token?'+scope)['token']
    headers={'Authorization':'Bearer '+token,'Accept':'application/vnd.oci.image.index.v1+json,application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json,application/vnd.docker.distribution.manifest.list.v2+json'}
    def manifest(tag):
        return read_public_json(opener,urllib.request.Request('https://ghcr.io/v2/pnx2003/skillsbench/manifests/'+tag,headers=headers))
    m=manifest(tag)
    if 'manifests' in m:
        entry=next(e for e in m['manifests'] if e.get('platform',{}).get('architecture')=='amd64' and e.get('platform',{}).get('os')=='linux')
        m=manifest(entry['digest'])
    def response_for(blob,offset=0):
        url='https://ghcr.io/v2/pnx2003/skillsbench/blobs/'+blob['digest']
        request_headers=dict(headers)
        if offset:request_headers['Range']=f'bytes={offset}-'
        try:return opener.open(urllib.request.Request(url,headers=request_headers),timeout=30)
        except urllib.error.HTTPError as e:
            if e.code not in [301,302,303,307,308]:raise
            redirected_headers={'Range':f'bytes={offset}-'} if offset else {}
            return opener.open(urllib.request.Request(e.headers['Location'],headers=redirected_headers),timeout=30)
    def download(blob,name):
        target=cache/name
        if target.exists() and target.stat().st_size==blob['size']:return target
        for attempt in range(3):
            offset=target.stat().st_size if target.exists() else 0
            if offset>=blob['size']:offset=0
            try:
                with response_for(blob,offset) as response:
                    append=bool(offset and response.status==206)
                    if append and not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                        raise OSError('Public image resume response does not match the saved byte offset')
                    with target.open('ab' if append else 'wb') as f:
                        shutil.copyfileobj(response,f,1024*1024)
                actual=target.stat().st_size
                if actual!=blob['size']:
                    raise OSError(f'Public image short read: expected {blob["size"]} bytes, received {actual}')
                print(json.dumps(dict(downloaded=name,bytes=actual,attempt=attempt+1,resumed_from=offset if append else 0)),flush=True)
                return target
            except (OSError,urllib.error.URLError):
                if attempt==2:raise
    config=download(m['config'],'config.json')
    layers=m['layers']
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        compressed=list(pool.map(lambda item:download(item[1],f'layer{item[0]}.tar.gz'),enumerate(layers)))
    uncompressed=[]
    for i,source in enumerate(compressed):
        target=cache/f'layer{i}.tar'
        with gzip.open(source,'rb') as src,target.open('wb') as dst:shutil.copyfileobj(src,dst,1024*1024)
        uncompressed.append(target)
    docker_manifest=[dict(Config=config.name,RepoTags=[image],Layers=[p.name for p in uncompressed])]
    manifest_path=cache/'manifest.json';manifest_path.write_text(json.dumps(docker_manifest))
    archive=cache/'image.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
        for p in [config,manifest_path,*uncompressed]:tar.add(p,arcname=p.name)
    out=dict(at=datetime.now(timezone.utc).isoformat(),image=image,archive=str(archive),
        archive_bytes=archive.stat().st_size,public_compressed_bytes=sum(l['size'] for l in layers),
        layer_count=len(layers),elapsed_seconds=time.monotonic()-started,
        original_image_config_preserved=True,layer_content_modified=False,
        platform='linux/amd64',docker_import_verified=False,live_vm_modified=False,
        scope='Public registry config and compressed layers exported to native Docker archive; no image changes or model inputs. Exact native image usability still requires Docker load and container startup.')
    metadata.write_text(json.dumps(out,indent=2)+'\n')
    return out


def main():
    out=prepare_archive()
    (ROOT/'artifacts/skills_public_image_archive_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)


if __name__=='__main__':main()
