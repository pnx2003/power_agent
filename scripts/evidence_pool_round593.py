"""Registered interchangeable Qwen3.5 replicas, twelve native requests per machine."""
import asyncio
import json
import os
import time
from pathlib import Path
from aiohttp import web
from scripts import qwen35_ephemeral_pool_round584 as base
D=Path('/cpfs01/pnx/power_agent/artifacts/qwen35_evidence_priority_round593_20261114')
base.D=D/'pool'
base.HOSTS=[f'http://109.22.128.{n}:18600' for n in (153,155,140,154,168,147,160,161,144,150,139)]+['http://109.22.118.0:18600','http://127.0.0.1:18610']
Parent=base.Pool
class Pool(Parent):
    def __init__(self,client):
        super().__init__(client)
        self.nodes={u:self.nodes[u] for u in base.HOSTS}
        status=base.D/'status.json'
        if status.exists():
            previous=json.loads(status.read_text()).get('nodes',{})
            for url,row in self.nodes.items():
                for key in ('completed','failures','native_verified'):
                    if key in previous.get(url,{}):row[key]=previous[url][key]
    async def monitor(self):
        while True:
            results=await asyncio.gather(*(self.probe(u) for u in self.nodes),return_exceptions=True)
            for u,value in zip(self.nodes,results):
                if isinstance(value,BaseException):self.nodes[u]['ready']=False
            p=base.D/'status.json';t=p.with_suffix('.tmp593')
            ready=sum(bool(x['ready']) for x in self.nodes.values())
            t.write_text(json.dumps(dict(at=time.time(),model=base.MODEL,per_host_cap=12,capacity=12*ready,registered_capacity=12*len(self.nodes),nodes=self.nodes),indent=2));t.replace(p)
            await asyncio.sleep(5)
    async def acquire(self,excluded,skills=False):
        while True:
            available=[u for u,x in self.nodes.items() if x['ready'] and x['active']<12 and u not in excluded]
            if available:
                u=min(available,key=lambda u:(self.nodes[u]['active'],self.nodes[u]['last_used']))
                self.nodes[u]['active']+=1;self.nodes[u]['last_used']=time.monotonic()
                return u,None
            if excluded and any(self.nodes[u]['ready'] for u in excluded):excluded.clear()
            await asyncio.sleep(.2)
base.Pool=Pool
if __name__=='__main__':
    for key in list(os.environ):
        if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
    app=web.Application(client_max_size=128*1024*1024)
    app.cleanup_ctx.append(base.lifetime)
    app.router.add_route('*','/{path:.*}',base.forward)
    web.run_app(app,host='127.0.0.1',port=18623,access_log=None,handler_cancellation=True)
