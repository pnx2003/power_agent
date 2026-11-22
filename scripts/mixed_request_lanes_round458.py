"""Six physical model requests per lane and host; request bodies stay intact."""
import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import sys
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import Response
import uvicorn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.queue_skills_tuning_round416 import read,write
RUN=ROOT/'artifacts/paper_skills_round458_20261101'
stats={}


def application(spec):
    semaphore=asyncio.Semaphore(spec['cap'])
    key=f"{spec['host']}:{spec['lane']}"
    stats[key]=dict(active=0,peak=0,calls=0,cap=spec['cap'])
    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(trust_env=False,timeout=1200.,limits=httpx.Limits(max_connections=32)) as client:
            app.state.client=client
            yield
    app=FastAPI(lifespan=lifespan)
    @app.api_route('/{path:path}',methods=['GET','POST'])
    async def forward(path:str,request:Request):
        body=await request.body()
        async def send():
            headers={k:v for k,v in request.headers.items() if k.lower() in ['content-type','authorization']}
            result=await app.state.client.request(request.method,spec['backend']+'/'+path,
                params=request.query_params,content=body,headers=headers)
            return Response(result.content,status_code=result.status_code,
                headers={'content-type':result.headers.get('content-type','application/json')})
        if request.method=='POST' and path in ['generate','v1/chat/completions','v1/completions','v1/responses']:
            async with semaphore:
                row=stats[key];row['active']+=1;row['peak']=max(row['peak'],row['active']);row['calls']+=1
                try:return await send()
                finally:row['active']-=1
        return await send()
    return app


async def main():
    allocation=read(RUN/'allocation.json')
    servers=[uvicorn.Server(uvicorn.Config(application(s),host='127.0.0.1',port=s['port'],
        log_level='warning')) for s in allocation['lanes']]
    async def monitor():
        while True:
            write(RUN/'lane_load.json',dict(at=time.time(),lanes=stats))
            await asyncio.sleep(5)
    await asyncio.gather(*(server.serve() for server in servers),monitor())


if __name__=='__main__':asyncio.run(main())
