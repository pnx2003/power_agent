"""Retry transient metadata failures without disrupting active cache downloads."""
import json
from pathlib import Path
import time
from http.server import ThreadingHTTPServer

import httpx
from scripts import skillsbench_download_proxy_round320 as cache

cache.UPSTREAM=('127.0.0.1',18841)

class RetryProxy(cache.Proxy):
    def forward(self):
        length=int(self.headers.get('Content-Length','0'))
        content=self.rfile.read(length) if length else None
        headers={k:v for k,v in self.headers.items() if k.lower() not in
            {'host','connection','proxy-connection','transfer-encoding','accept-encoding'}}
        for attempt in range(4):
            try:
                with httpx.Client(proxy='http://127.0.0.1:18841',trust_env=False,
                                  timeout=1200,follow_redirects=True) as client:
                    response=client.request(self.command,self.path,headers=headers,content=content)
                if response.status_code in {502,503,504}:
                    response.raise_for_status()
                break
            except httpx.HTTPError as error:
                if attempt==3:
                    self.send_error(502,str(error).splitlines()[0][:200]);return
                cache.event(status='front_retry',attempt=attempt+1,error=str(error).splitlines()[0][:220])
                time.sleep(attempt+1)
        try:
            self.send_response(response.status_code)
            for key,value in response.headers.items():
                if key.lower() not in {'content-length','transfer-encoding','connection','content-encoding'}:
                    self.send_header(key,value)
            size=response.headers.get('content-length','0') if self.command=='HEAD' else str(len(response.content))
            self.send_header('Content-Length',size);self.end_headers()
            if self.command!='HEAD':self.wfile.write(response.content)
        except (BrokenPipeError,ConnectionResetError):self.close_connection=True

if __name__=='__main__':
    ThreadingHTTPServer(('127.0.0.1',18842),RetryProxy).serve_forever()
