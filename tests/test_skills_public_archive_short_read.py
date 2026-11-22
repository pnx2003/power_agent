"""Observed exporter short-read failure and HTTP Range fallback."""
import gzip
import io
import json
import tarfile
import urllib.error

import pytest
from scripts.prepare_skills_public_image_archive import prepare_archive


class Reply(io.BytesIO):
    def __init__(self,body,status=200,content_range=''):
        super().__init__(body);self.status=status;self.headers={'Content-Range':content_range}


@pytest.mark.parametrize('range_mode',['supported','ignored','wrong_offset'])
def test_short_read_retries_preserving_complete_original_layer(tmp_path,monkeypatch,range_mode):
    original=b'original public layer content\n'*100
    compressed=gzip.compress(original)
    config=b'{"architecture":"amd64","os":"linux"}'
    manifest=dict(config=dict(digest='config',size=len(config)),layers=[dict(digest='layer',size=len(compressed))])
    requests=[];downloads=0
    class Opener:
        def open(self,request,timeout):
            nonlocal downloads
            url=request if isinstance(request,str) else request.full_url
            headers={} if isinstance(request,str) else {k.lower():v for k,v in request.header_items()}
            requests.append((url,headers))
            if '/token?' in url:return Reply(json.dumps(dict(token='public-test')).encode())
            if '/manifests/' in url:return Reply(json.dumps(manifest).encode())
            if url.endswith('/config'):return Reply(config)
            if '/blobs/layer' in url:
                raise urllib.error.HTTPError(url,307,'redirect',{'Location':'https://download.invalid/blob'},None)
            downloads+=1
            assert 'authorization' not in headers
            if downloads==1:return Reply(compressed[:len(compressed)//2])
            if range_mode=='wrong_offset':return Reply(compressed,206,f'bytes 0-{len(compressed)-1}/{len(compressed)}')
            if range_mode=='supported':
                offset=int(headers['range'][len('bytes='):-1]);return Reply(compressed[offset:],206,f'bytes {offset}-{len(compressed)-1}/{len(compressed)}')
            return Reply(compressed)
    monkeypatch.setattr('scripts.prepare_skills_public_image_archive.urllib.request.build_opener',lambda *args:Opener())
    if range_mode=='wrong_offset':
        with pytest.raises(OSError,match='saved byte offset'):
            prepare_archive('ghcr.io/pnx2003/skillsbench:test-image',tmp_path)
        assert downloads==3
        assert (tmp_path/'test-image/layer0.tar.gz').read_bytes()==compressed[:len(compressed)//2]
        return
    result=prepare_archive('ghcr.io/pnx2003/skillsbench:test-image',tmp_path)
    assert downloads==2
    assert any(headers.get('range') for url,headers in requests if url=='https://download.invalid/blob')
    with tarfile.open(result['archive'],'r:gz') as archive:
        assert archive.extractfile('layer0.tar').read()==original
        assert archive.extractfile('config.json').read()==config
