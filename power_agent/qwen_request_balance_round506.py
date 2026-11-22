"""Share the existing twelve-request budget on each live Qwen3.5 endpoint."""
import asyncio,fcntl,time
from pathlib import Path
S=Path('/cpfs01/pnx/power_agent/artifacts/automationbench_search_round468_20261101/request_slots');E={'local':'http://109.22.117.207:18600','141':'http://109.22.128.141:18600'};cache={};guard=asyncio.Lock()
async def bounded(physical,transport,client,path,payload,audit):
 lease=None
 while lease is None:
  async with guard:
   if time.monotonic()-cache.get('at',0)>.75:
    async def probe(h):
     try:
      r=await client.get(E[h]+'/get_load',timeout=3);r.raise_for_status();rows=r.json()
      if rows is None:
       health=await client.get(E[h]+'/health',timeout=3);health.raise_for_status();rows=[]
      return h,sum(x.get('num_reqs',0) for x in rows)
     except Exception:return h,float('inf')
    cache.update(at=time.monotonic(),loads=dict(await asyncio.gather(*(probe(h) for h in E))))
   for h in sorted(E,key=lambda h:cache['loads'][h]):
    if cache['loads'][h]==float('inf'):continue
    for i in range(12):
     f=(S/f'host_{h}_{i}').open('a')
     try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:f.close();continue
     lease=f;endpoint=E[h];break
    if lease:break
  if lease is None:await asyncio.sleep(.1)
 token=transport.backend_context.set(endpoint)
 try:return await physical(client,path,payload,audit)
 finally:transport.backend_context.reset(token);lease.close()
