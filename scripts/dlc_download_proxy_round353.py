"""Node-independent VM asset proxy; direct downloads, separate writable caches."""
import argparse
from http.server import ThreadingHTTPServer
import os
from pathlib import Path
import shutil
import sys
from urllib.parse import urlsplit

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import skillsbench_download_proxy_round320 as cache

ASSETS=ROOT/'artifacts/skillsbench_official_round312_20261019'
FILES={name:ASSETS/name for name in ['runtime.tar.gz','tasks_repair_round320.tar.gz','official_agent_runtime_round320.tar.gz']}
FILES['verifier-tools.tar.gz']=ASSETS/'runtime/verifier-tools.tar.gz'


class DLCProxy(cache.Proxy):
    def forward(self):
        url=urlsplit(self.path)
        if url.hostname!='skillsbench-runtime.local':return super().forward()
        path=FILES.get(url.path.lstrip('/'))
        if path is None or self.command not in ('GET','HEAD'):self.send_error(404);return
        self.send_response(200);self.send_header('Content-Length',str(path.stat().st_size))
        self.send_header('Content-Type','application/octet-stream');self.end_headers()
        if self.command=='GET':
            with path.open('rb') as source:shutil.copyfileobj(source,self.wfile,131072)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cache-dir',type=Path,required=True);parser.add_argument('--port',type=int,default=18844);args=parser.parse_args()
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(key,None)
    # Hard links reuse existing bytes; new .partial files belong to this pack.
    if not args.cache_dir.exists():shutil.copytree(cache.CACHE,args.cache_dir,copy_function=os.link,ignore=shutil.ignore_patterns('*.partial','*.tmp'))
    cache.CACHE=args.cache_dir;cache.UPSTREAM=None
    ThreadingHTTPServer(('127.0.0.1',args.port),DLCProxy).serve_forever()
