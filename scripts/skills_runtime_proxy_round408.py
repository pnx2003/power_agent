"""Resumable asset endpoint, alongside existing proxies without interrupting them."""
from pathlib import Path
import argparse,re,socket
import json,sys
from http.server import ThreadingHTTPServer
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dlc_download_proxy_round353 as proxy
from power_agent.skills_runtime_assets_round408 import serve_asset
from urllib.parse import urlsplit

class AssetProxy(proxy.DLCProxy):
    def forward(self):
        url=urlsplit(self.path)
        if url.hostname!='skillsbench-runtime.local':return super().forward()
        files=dict(proxy.FILES)
        public=proxy.ASSETS/'public_downloads_round390';manifest=public/'manifest.json'
        if manifest.exists():files.update({name:public/file for name,file in json.loads(manifest.read_text()).items()})
        path=files.get(url.path.lstrip('/'))
        parts=url.path.strip('/').split('/')
        if len(parts)==3 and parts[0]=='task-payloads' and re.fullmatch(r'[0-9-]+',parts[1]) and re.fullmatch(r'[a-zA-Z0-9_-]+\.tar\.gz',parts[2]):
            path=ROOT/'artifacts/skills_task_payloads_round410'/parts[1]/parts[2]
        if path is None:self.send_error(404);return
        serve_asset(self,path)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=18848);args=parser.parse_args()
    # Keep the VM cache transport, with direct outbound downloads as requested.
    proxy.cache.EGRESS_PROXY=None
    proxy.cache.UPSTREAM=None
    ThreadingHTTPServer(('127.0.0.1',args.port),AssetProxy).serve_forever()
