"""Keep old Qwen3.5 URLs serving Qwen3.5 while the two model hosts change."""
import asyncio,fcntl,json,os,random,time
from pathlib import Path
from contextlib import asynccontextmanager
import httpx,uvicorn
from fastapi import FastAPI,Request
from fastapi.responses import Response,StreamingResponse
ROOT=Path('/cpfs01/pnx/power_agent');RUN=ROOT/'artifacts/qwen_gemma_rebalance_round478_20261101';SLOTS=ROOT/'artifacts/automationbench_search_round468_20261101/request_slots'
ROLE=os.environ['REBALANCE_ROLE'];LOCAL='http://127.0.0.1:18601' if ROLE=='qwen35_gemma' else None
ENDPOINTS={'local':'http://109.22.117.207:18600',**{h:f'http://109.22.128.{h}:18600' for h in ['168','153','155','140','154']}}
ready={};load={h:0 for h in ENDPOINTS};local_slots=asyncio.Semaphore(12)
async def monitor(client):
 while True:
  async def check(host,url):
   try:r=await client.get(url+'/health',timeout=2);ready[host]=r.status_code==200
   except httpx.HTTPError:ready[host]=False
  await asyncio.gather(*(check(h,e) for h,e in {**ENDPOINTS,**({'self':LOCAL} if LOCAL else {})}.items()))
  await asyncio.sleep(3)
@asynccontextmanager
async def lifespan(app):
 async with httpx.AsyncClient(trust_env=False,timeout=1200,limits=httpx.Limits(max_connections=100)) as client:
  app.state.client=client;task=asyncio.create_task(monitor(client));yield;task.cancel()
app=FastAPI(lifespan=lifespan)
@app.api_route('/{path:path}',methods=['GET','POST'])
async def forward(path:str,request:Request):
 body=await request.body();slot=None;local=False;host=None
 generation=request.method=='POST' and path in ['generate','v1/chat/completions','v1/completions','v1/responses']
 if generation and body and path.startswith('v1/'):
  model=json.loads(body).get('model','')
  if '3.6' in model:return Response('Use port8000 for Qwen3.6',status_code=400)
 if LOCAL and ready.get('self'):
  endpoint=LOCAL;local=generation
  if local:await local_slots.acquire()
 else:
  while True:
   hosts=[h for h in ENDPOINTS if ready.get(h)];random.shuffle(hosts);hosts.sort(key=lambda h:load[h])
   if not generation and hosts:host=hosts[0];endpoint=ENDPOINTS[host];break
   for h in hosts:
    for index in range(12):
     f=(SLOTS/f'host_{h}_{index}').open('a')
     try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:f.close();continue
     slot=f;host=h;endpoint=ENDPOINTS[h];break
    if slot:break
   if slot:break
   await asyncio.sleep(.1)
  if generation:load[host]+=1
 def release():
  if local:local_slots.release()
  if slot:slot.close();load[host]-=1
 try:
  headers={k:v for k,v in request.headers.items() if k.lower() in ['content-type','authorization']}
  req=app.state.client.build_request(request.method,endpoint+'/'+path,params=request.query_params,content=body,headers=headers)
  response=await app.state.client.send(req,stream=True)
 except BaseException:release();raise
 async def content():
  try:
   async for chunk in response.aiter_bytes():yield chunk
  finally:await response.aclose();release()
 if generation:
  with (RUN/(ROLE+'_compat_requests.jsonl')).open('a') as f:f.write(json.dumps(dict(at=time.time(),target=endpoint,status=response.status_code))+'\n')
 return StreamingResponse(content(),status_code=response.status_code,headers={'content-type':response.headers.get('content-type','application/json')})
if __name__=='__main__':uvicorn.run(app,host='0.0.0.0',port=18600,log_level='warning')
