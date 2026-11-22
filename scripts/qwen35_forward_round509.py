"""Keep the retired local Qwen3.5 address on the surviving Qwen3.5 model."""
import asyncio,fcntl,os
from pathlib import Path
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
import httpx
from fastapi import FastAPI,Request
from fastapi.responses import Response
app=FastAPI();client=httpx.AsyncClient(trust_env=False,timeout=1800)
DEST='http://109.22.128.141:18600'
S=Path('/cpfs01/pnx/power_agent/artifacts/automationbench_search_round468_20261101/request_slots');S.mkdir(exist_ok=True)
@app.api_route('/{path:path}',methods=['GET','POST','PUT','DELETE'])
async def forward(path:str,request:Request):
 lease=None
 if request.method=='POST' and path in ('generate','v1/chat/completions','v1/completions'):
  while lease is None:
   for i in range(12):
    f=(S/f'host_141_{i}').open('a')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:f.close();continue
    lease=f;break
   if lease is None:await asyncio.sleep(.1)
 try:
  headers={k:v for k,v in request.headers.items() if k.lower() not in ('host','content-length','connection')}
  r=await client.request(request.method,DEST+'/'+path,params=request.query_params,content=await request.body(),headers=headers)
  return Response(r.content,status_code=r.status_code,headers={k:v for k,v in r.headers.items() if k.lower() in ('content-type',)})
 finally:
  if lease:lease.close()
if __name__=='__main__':
 import argparse,uvicorn
 p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=18600);a=p.parse_args();uvicorn.run(app,host='0.0.0.0',port=a.port,log_level='warning')
