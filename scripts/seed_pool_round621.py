"""Dedicated new-node pool; add the local actor after the prior campaign ends."""
import asyncio
from collections import deque
import json
import os
import time
from aiohttp import web
from scripts import qwen35_ephemeral_pool_round584 as base
from scripts.audit_seed_triplets_round621 import D

base.D=D/'pool'
REMOTE='http://109.22.128.142:18600'
LOCAL='http://127.0.0.1:18610'
FALLBACK='http://127.0.0.1:18623'
Parent=base.Pool


class Pool(Parent):
    def __init__(self,client):
        self.client=client
        self.nodes={u:dict(ready=False,active=0,completed=0,failures=0,last_used=0) for u in [REMOTE,LOCAL,FALLBACK]}
        self.rids={}
        self.waiting_requests=0
        self.admission_queue=deque()
        self.cutover=json.loads((D/'protocol.json').read_text())['local_cutover_epoch']

    async def monitor(self):
        while True:
            urls=[u for u in self.nodes if u!=LOCAL or time.time()>=self.cutover]
            urls=[u for u in urls if u!=FALLBACK]
            await asyncio.gather(*(self.probe(u) for u in urls),return_exceptions=True)
            # Before handover, share the old local pool's physical twelve-slot
            # admission instead of giving two pools independent local slots.
            fallback=self.nodes[FALLBACK]
            needed=(time.time()<self.cutover and not self.nodes[REMOTE]['ready']) or fallback['active']>0
            if needed:
                try:
                    async with self.client.get(FALLBACK+'/health',timeout=base.ClientTimeout(total=3)) as response:
                        fallback['ready']=response.status==200
                except Exception:
                    fallback['ready']=False
            else:
                fallback['ready']=False
            p=base.D/'status.json';t=p.with_suffix('.tmp')
            t.write_text(json.dumps(dict(at=time.time(),per_host_cap=12,
                local_failover621=True,capacity=sum(12 for r in self.nodes.values() if r['ready']),
                waiting_requests=self.waiting_requests,admission_policy='fifo',nodes=self.nodes),indent=2));t.replace(p)
            await asyncio.sleep(5)

    async def acquire(self,excluded,skills=False):
        started=time.monotonic()
        self.waiting_requests+=1
        try:
            result=await self._acquire(excluded,skills)
            with (base.D/'admission_round623.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(at=time.time(),wait_seconds=time.monotonic()-started,
                    endpoint=result[0],waiting_requests=self.waiting_requests-1))+'\n')
            return result
        finally:
            self.waiting_requests-=1

    async def _acquire(self,excluded,skills=False):
        ticket=object()
        self.admission_queue.append(ticket)
        try:
            while True:
                available=[u for u,r in self.nodes.items() if r['ready'] and r['active']<12 and u not in excluded]
                if any(u!=FALLBACK for u in available):
                    available=[u for u in available if u!=FALLBACK]
                if available and self.admission_queue[0] is ticket:
                    u=min(available,key=lambda u:(self.nodes[u]['active'],self.nodes[u]['last_used']))
                    self.nodes[u]['active']+=1;self.nodes[u]['last_used']=time.monotonic()
                    return u,None
                if excluded and any(r['ready'] for r in self.nodes.values()):excluded.clear()
                await asyncio.sleep(.05)
        finally:
            self.admission_queue.remove(ticket)


base.Pool=Pool
if __name__=='__main__':
    for k in list(os.environ):
        if k.lower() in ['http_proxy','https_proxy','all_proxy']:os.environ.pop(k)
    app=web.Application(client_max_size=128*1024*1024);app.cleanup_ctx.append(base.lifetime)
    app.router.add_route('*','/{path:.*}',base.forward)
    web.run_app(app,host='127.0.0.1',port=18624,access_log=None,handler_cancellation=True)
