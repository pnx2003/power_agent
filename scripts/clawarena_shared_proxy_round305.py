"""Pass-through chat gateway respecting the existing shared eight-slot registry."""
import asyncio,json,sys,uuid
from pathlib import Path
from datetime import datetime,timezone
import httpx
from fastapi import FastAPI,Request
from fastapi.responses import JSONResponse
import uvicorn
ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT))
from scripts.shared_endpoint_actor_reservations import acquire,release
DEST=ROOT/'artifacts/clawarena_team_smoke_round305_20261018';DEST.mkdir(exist_ok=True)
HOSTS=[f'http://109.22.128.{n}:18600/v1' for n in [150,148,147,157,161,144,162]]+['http://127.0.0.1:18610/v1'];app=FastAPI();cursor=0
@app.get('/health')
async def health():return {'status':'ok','model':'Qwen3.5-35B-A3B','cap_per_endpoint':8}
@app.get('/v1/models')
async def models():return {'object':'list','data':[{'id':'Qwen/Qwen3.5-35B-A3B','object':'model'}]}
@app.post('/v1/chat/completions')
async def chat(request:Request):
 global cursor
 body=await request.json();job='clawarena-team305-'+str(uuid.uuid4());claim=None;host=None
 while claim is None:
  for offset in range(len(HOSTS)):
   h=HOSTS[(cursor+offset)%len(HOSTS)];claim=await asyncio.to_thread(acquire,h,1,job,'clawarena-team-smoke')
   if claim is not None:host=h;cursor=(cursor+offset+1)%len(HOSTS);break
  if claim is None:await asyncio.sleep(1)
 try:
  async with httpx.AsyncClient(trust_env=False,timeout=600.) as client:r=await client.post(host+'/chat/completions',json=body,headers={'Authorization':'Bearer EMPTY'})
  d=r.json()
  with (DEST/'physical_calls.jsonl').open('a') as f:f.write(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),endpoint=host,status=r.status_code,model=body.get('model'),usage=d.get('usage'),tool_definitions=len(body.get('tools',[])),finish_reasons=[c.get('finish_reason') for c in d.get('choices',[])]))+'\n')
  return JSONResponse(d,status_code=r.status_code)
 finally:await asyncio.to_thread(release,claim['token'],'ClawArena-Team request terminal')
if __name__=='__main__':uvicorn.run(app,host='127.0.0.1',port=18720,log_level='warning')
