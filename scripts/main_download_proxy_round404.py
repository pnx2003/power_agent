"""Node-local download cache and shared read-only, prebuilt runtime assets."""
import argparse
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dlc_download_proxy_round353 as proxy


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cache-dir',type=Path,required=True)
    args=parser.parse_args()
    for key in list(os.environ):
        if key.lower() in ['http_proxy','https_proxy','all_proxy']:os.environ.pop(key)
    public=proxy.ASSETS/'public_downloads_round390'
    if (public/'manifest.json').exists():
        proxy.FILES.update({name:public/filename for name,filename in json.loads((public/'manifest.json').read_text()).items()})
    if not args.cache_dir.exists():
        shutil.copytree(proxy.cache.CACHE,args.cache_dir,copy_function=os.link,
            ignore=shutil.ignore_patterns('*.partial','*.tmp'))
    proxy.cache.CACHE=args.cache_dir;proxy.cache.UPSTREAM=None
    ThreadingHTTPServer(('127.0.0.1',18844),proxy.DLCProxy).serve_forever()
