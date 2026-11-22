"""Route one VM relay to fixed experiment arms and a shared fixed judge."""
import json,os
from pathlib import Path
import httpx
from fastapi import FastAPI,Request,Response
import uvicorn
D=Path(os.environ.get('NEW_BENCH_CAMPAIGN_ROOT','/cpfs01/pnx/power_agent/artifacts/full_six_nodes_round538_20261106'))
CONF=json.loads((D/'saas_router.json').read_text());app=FastAPI()

@app.get('/health')
async def health():return {'status':'ready'}

async def forward(request,url):
    async with httpx.AsyncClient(trust_env=False,timeout=1250) as client:
        result=await client.post(url,json=await request.json())
        return Response(result.content,status_code=result.status_code,media_type=result.headers.get('content-type','application/json'))

@app.post('/fixed-judge/v1/chat/completions')
async def judge(request:Request):
    return await forward(request,CONF['base']+'/fixed-judge/v1/chat/completions')

@app.post('/{variant}/{arm}/{task}/v1/chat/completions')
async def actor(variant:str,arm:str,task:str,request:Request):
    return await forward(request,CONF[variant]+f'/{arm}/{task}/v1/chat/completions')

if __name__=='__main__':
    for key in list(os.environ):
        if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
    uvicorn.run(app,host='127.0.0.1',port=CONF['port'],log_level='warning')
