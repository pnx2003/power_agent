"""Cache complete Ubuntu packages and retry mirror downloads before serving Docker."""
import argparse
import json
import os
from pathlib import Path
import select
import socket
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import httpx

for _key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
    os.environ.pop(_key,None)

ROOT=Path('/cpfs01/pnx/power_agent/artifacts/skillsbench_official_round312_20261019')
CACHE=ROOT/'download_cache_round320'
UPSTREAM=None  # External downloads connect directly; internal cache fronts may chain locally.
EGRESS_PROXY=None
APT_HOSTS={'archive.ubuntu.com','security.ubuntu.com','deb.debian.org','security.debian.org'}
ARCHIVE_HOSTS={'dlcdn.apache.org','archive.apache.org'}
LOCKS={}
LOCK=threading.Lock()
REGISTRY_TOKENS={}

def registry_token(repository):
    cached=REGISTRY_TOKENS.get(repository)
    if cached and time.time()<cached[0]:return cached[1]
    with httpx.Client(proxy=EGRESS_PROXY,trust_env=False,timeout=60) as client:
        response=client.get('https://auth.docker.io/token',params={'service':'registry.docker.io','scope':'repository:'+repository+':pull'})
        response.raise_for_status();data=response.json();token=data['token']
    REGISTRY_TOKENS[repository]=(time.time()+int(data.get('expires_in',300))-30,token)
    return token

def registry_response(path,headers,method):
    repository=path.removeprefix('/v2/').split('/manifests/')[0].split('/blobs/')[0].split('/referrers/')[0]
    token=registry_token(repository)
    request_headers={'Authorization':'Bearer '+token,'Accept':headers.get('Accept','application/vnd.docker.distribution.manifest.v2+json')}
    if '/blobs/' in path and method=='GET':
        destination=CACHE/'registry'/repository/path.rsplit('/',1)[-1].replace(':','_')
        with LOCK:lock=LOCKS.setdefault(str(destination),threading.Lock())
        with lock:
            if not destination.exists():
                destination.parent.mkdir(parents=True,exist_ok=True)
                temporary=destination.with_suffix('.partial')
                for attempt in range(5):
                    try:
                        with httpx.Client(proxy=EGRESS_PROXY,trust_env=False,timeout=120,follow_redirects=True) as client:
                            with client.stream('GET','https://registry-1.docker.io'+path,headers=request_headers) as response:
                                if response.status_code==401:
                                    REGISTRY_TOKENS.pop(repository,None)
                                    request_headers['Authorization']='Bearer '+registry_token(repository)
                                response.raise_for_status();expected=response.headers.get('content-length')
                                with temporary.open('wb') as f:
                                    for chunk in response.iter_bytes():f.write(chunk)
                        if expected and temporary.stat().st_size!=int(expected):raise IOError('Incomplete registry layer')
                        temporary.replace(destination)
                        event(status='registry_cached',repository=repository,bytes=destination.stat().st_size)
                        break
                    except (httpx.HTTPError,OSError):
                        temporary.unlink(missing_ok=True)
                        if attempt==4:raise
            return 200,{'Content-Type':'application/octet-stream'},destination
    for attempt in range(5):
        try:
            with httpx.Client(proxy=EGRESS_PROXY,trust_env=False,timeout=60,follow_redirects=True) as client:
                response=client.request(method,'https://registry-1.docker.io'+path,headers=request_headers)
            if response.status_code==401 and attempt<4:
                REGISTRY_TOKENS.pop(repository,None)
                request_headers['Authorization']='Bearer '+registry_token(repository)
                continue
            if '/referrers/' in path and response.status_code==404:
                return 404,dict(response.headers),response.content
            response.raise_for_status()
            return response.status_code,dict(response.headers),response.content
        except httpx.HTTPError:
            if attempt==4:raise

def event(**record):
    with (ROOT/'download_proxy_round320.jsonl').open('a') as f:
        f.write(json.dumps(dict(at=time.time(),**record))+'\n')

def fetch_package(url, max_age=None):
    parsed=urlsplit(url)
    path=CACHE/'python'/Path(parsed.path).name if parsed.hostname=='files.pythonhosted.org' else CACHE/parsed.hostname/parsed.path.lstrip('/')
    with LOCK:lock=LOCKS.setdefault(str(path),threading.Lock())
    with lock:
        if path.exists() and (max_age is None or time.time()-path.stat().st_mtime<max_age):return path
        path.parent.mkdir(parents=True,exist_ok=True)
        candidates=[url.replace('http://','https://',1)]
        if parsed.hostname in {'archive.ubuntu.com','security.ubuntu.com'}:
            candidates=['https://mirrors.aliyun.com'+parsed.path,
                        'https://mirrors.cloud.tencent.com'+parsed.path]+candidates
        elif parsed.hostname in {'deb.debian.org','security.debian.org'}:
            candidates=['https://mirrors.aliyun.com'+parsed.path,
                        'https://mirrors.cloud.tencent.com'+parsed.path]+candidates
        for attempt in range(9):
            target=candidates[attempt%len(candidates)]
            temporary=path.with_name(path.name+'.partial')
            try:
                with httpx.Client(proxy=EGRESS_PROXY,trust_env=False,
                                  timeout=90,follow_redirects=True) as client:
                    with client.stream('GET',target) as response:
                        response.raise_for_status()
                        expected=response.headers.get('content-length')
                        with temporary.open('wb') as output:
                            for chunk in response.iter_bytes():output.write(chunk)
                if expected and temporary.stat().st_size!=int(expected):
                    raise IOError('Incomplete upstream package')
                if parsed.path.endswith('.whl'):
                    with zipfile.ZipFile(temporary) as wheel:
                        if wheel.testzip() is not None:raise IOError('Incomplete Python wheel')
                temporary.replace(path)
                event(url=url,mirror=target,bytes=path.stat().st_size,attempt=attempt+1,status='cached')
                return path
            except (httpx.HTTPError,OSError,zipfile.BadZipFile) as error:
                temporary.unlink(missing_ok=True)
                if (isinstance(error,httpx.HTTPStatusError) and error.response.status_code in {403,404}
                        and target==url.replace('http://','https://',1)):
                    raise
                event(url=url,attempt=attempt+1,status='retry',error=str(error)[:300])
                time.sleep(min(3,attempt*.5))
        raise IOError('Package unavailable after mirror retries: '+url)

class Proxy(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*args):pass

    def do_CONNECT(self):
        target=urlsplit('//'+self.path)
        upstream=socket.create_connection((target.hostname,target.port or 443) if UPSTREAM is None else UPSTREAM,timeout=30)
        try:
            if UPSTREAM is not None:
                upstream.sendall(('CONNECT '+self.path+' HTTP/1.1\r\nHost: '+self.path+'\r\n\r\n').encode())
                header=b''
                while not header.endswith(b'\r\n\r\n'):
                    data=upstream.recv(1)
                    if not data:raise IOError('Upstream CONNECT closed')
                    header+=data
                if b' 200 ' not in header.split(b'\r\n')[0]:
                    self.send_error(502,'Upstream CONNECT failed');return
            self.send_response(200,'Connection established');self.end_headers()
            upstream.settimeout(None);self.connection.settimeout(None)
            while True:
                ready,_,_=select.select([self.connection,upstream],[],[],180)
                if not ready:return
                for source in ready:
                    data=source.recv(131072)
                    if not data:return
                    (upstream if source is self.connection else self.connection).sendall(data)
        except (OSError,ValueError):pass
        finally:upstream.close();self.close_connection=True

    def do_GET(self):self.forward()
    def do_HEAD(self):self.forward()
    def do_POST(self):self.forward()

    def forward(self):
        url=self.path
        parsed=urlsplit(url)
        try:
            if parsed.hostname=='skillsbench-registry.local':
                if parsed.path in {'/v2/','/v2'}:
                    status,headers,payload=200,{'Docker-Distribution-Api-Version':'registry/2.0'},b'{}'
                else:status,headers,payload=registry_response(parsed.path,self.headers,self.command)
                size=payload.stat().st_size if isinstance(payload,Path) else len(payload)
                if self.command=='HEAD':size=int(headers.get('content-length',size))
                self.send_response(status)
                for key,value in headers.items():
                    if key.lower() not in {'content-length','transfer-encoding','connection','content-encoding'}:self.send_header(key,value)
                self.send_header('Content-Length',str(size));self.end_headers()
                if self.command!='HEAD':
                    if isinstance(payload,Path):
                        with payload.open('rb') as f:
                            while chunk:=f.read(131072):self.wfile.write(chunk)
                    else:self.wfile.write(payload)
                return
            apt_index=parsed.hostname in APT_HOSTS and '/dists/' in parsed.path
            if self.command in {'GET','HEAD'} and (apt_index or (parsed.hostname in APT_HOSTS and parsed.path.endswith('.deb')) or
                    (parsed.hostname=='files.pythonhosted.org' and parsed.path.endswith(('.whl','.tar.gz'))) or
                    (parsed.hostname in ARCHIVE_HOSTS and parsed.path.endswith(('.tgz','.tar.gz','.zip')))):
                try:
                    path=fetch_package(url,max_age=300) if apt_index else fetch_package(url)
                except httpx.HTTPStatusError as error:
                    self.send_error(error.response.status_code);return
                self.send_response(200);self.send_header('Content-Length',str(path.stat().st_size))
                self.send_header('Content-Type','application/octet-stream');self.end_headers()
                if self.command!='HEAD':
                    with path.open('rb') as f:
                        while chunk:=f.read(131072):self.wfile.write(chunk)
                return
            headers={k:v for k,v in self.headers.items() if k.lower() not in
                     {'host','connection','proxy-connection','transfer-encoding'}}
            length=int(self.headers.get('Content-Length','0'))
            content=self.rfile.read(length) if length else None
            python_index=parsed.hostname=='skillsbench-cache.local' and parsed.path.startswith('/pypi/simple/')
            if python_index:
                url='https://pypi.org'+parsed.path.removeprefix('/pypi')
                headers['Accept']='text/html'
                headers.pop('Accept-Encoding',None)
            # HTTPS avoids the unreliable plain HTTP path of the download proxy.
            if parsed.hostname in APT_HOSTS or parsed.hostname=='files.pythonhosted.org':url=url.replace('http://','https://',1)
            with httpx.Client(proxy=EGRESS_PROXY,trust_env=False,timeout=90,follow_redirects=True) as client:
                response=client.request(self.command,url,headers=headers,content=content)
            payload=response.content.replace(b'https://files.pythonhosted.org/',b'http://files.pythonhosted.org/') if python_index else response.content
            self.send_response(response.status_code)
            for key,value in response.headers.items():
                if key.lower() not in {'content-length','transfer-encoding','connection','content-encoding'}:
                    self.send_header(key,value)
            size=response.headers.get('content-length','0') if self.command=='HEAD' else str(len(payload))
            self.send_header('Content-Length',size);self.end_headers()
            if self.command!='HEAD':self.wfile.write(payload)
        except (httpx.HTTPError,OSError) as error:
            event(url=url,status='error',error=str(error)[:300])
            if not isinstance(error,(BrokenPipeError,ConnectionResetError)):
                self.send_error(502,str(error).splitlines()[0][:200])

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=18841)
    args=parser.parse_args();CACHE.mkdir(parents=True,exist_ok=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Proxy).serve_forever()
