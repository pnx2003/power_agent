"""Stable local endpoint for short native TB trials on an ephemeral Qwen host."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import sys
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import Response, JSONResponse
import uvicorn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from power_agent.native_request_slots_round348 import native_request_slot

LOCAL='http://127.0.0.1:18600'


def application(preferred,port):
    state=dict(pid=os.getpid(),preferred=preferred,fallback=LOCAL,port=port,
               active=0,peak=0,successful={},failures=0,started=time.time())
    destination=ROOT/f'artifacts/temporary_qwen_round415_20261029/proxy_{port}.json'
    cache={}
    def checkpoint():
        destination.parent.mkdir(parents=True,exist_ok=True)
        tmp=destination.with_suffix('.tmp');tmp.write_text(json.dumps(dict(state,at=time.time()),indent=2));tmp.replace(destination)
    @asynccontextmanager
    async def lifespan(app):
        app.state.client=httpx.AsyncClient(trust_env=False,timeout=httpx.Timeout(1200,connect=5))
        checkpoint()
        yield
        await app.state.client.aclose()
    app=FastAPI(lifespan=lifespan)
    async def healthy(endpoint,refresh=False):
        now=time.monotonic()
        if not refresh and endpoint in cache and now-cache[endpoint][0]<5:return cache[endpoint][1]
        try:
            r=await app.state.client.get(endpoint+'/model_info',timeout=3)
            good=r.status_code==200 and Path(r.json().get('model_path','')).name=='Qwen3.5-35B-A3B'
        except (httpx.HTTPError,ValueError):good=False
        cache[endpoint]=(now,good)
        return good
    @app.get('/proxy_status')
    async def status():
        return dict(state,preferred_ready=await healthy(preferred),at=time.time())
    async def call(endpoint,request,body):
        path='/'+request.path_params['path']
        target=endpoint+path+('?' + str(request.query_params) if request.query_params else '')
        headers={k:v for k,v in request.headers.items() if k.lower() in ['content-type','authorization']}
        task=asyncio.create_task(app.state.client.request(request.method,target,content=body,headers=headers))
        try:
            while True:
                try:return await asyncio.wait_for(asyncio.shield(task),10)
                except asyncio.TimeoutError:
                    if not await healthy(endpoint,refresh=True):
                        raise httpx.ConnectError('Temporary model service became unavailable')
        finally:
            if not task.done():
                task.cancel()
                try:await task
                except asyncio.CancelledError:pass
    @app.api_route('/{path:path}',methods=['GET','POST'])
    async def forward(request:Request):
        body=await request.body()
        candidates=[e for e in [preferred,LOCAL] if await healthy(e)]
        for endpoint in candidates:
            try:
                if request.method=='POST':
                    # The client reserves its stable proxy alias; this second
                    # admission accounts for the actual physical model host.
                    async with native_request_slot(endpoint,f'temporary415-{port}-{id(request)}',0):
                        state['active']+=1;state['peak']=max(state['peak'],state['active']);checkpoint()
                        try:r=await call(endpoint,request,body)
                        finally:state['active']-=1;checkpoint()
                else:r=await call(endpoint,request,body)
                if r.status_code>=500:
                    state['failures']+=1;cache.pop(endpoint,None);continue
                if request.method=='POST':
                    state['successful'][endpoint]=state['successful'].get(endpoint,0)+1;checkpoint()
                return Response(content=r.content,status_code=r.status_code,
                                media_type=r.headers.get('content-type','application/json'))
            except httpx.HTTPError:
                state['failures']+=1;cache.pop(endpoint,None);checkpoint()
        return JSONResponse(dict(error='No healthy Qwen backend available'),status_code=503)
    return app


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--preferred',required=True);parser.add_argument('--port',type=int,required=True)
    args=parser.parse_args()
    uvicorn.run(application(args.preferred,args.port),host='127.0.0.1',port=args.port,log_level='warning')
