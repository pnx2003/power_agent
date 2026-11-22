"""Same-model failover across the four remote replicas; never use local GPUs."""
import asyncio
import json
import time
from pathlib import Path

from aiohttp import web
from scripts import qwen35_ephemeral_pool_round584 as base

R = Path('/cpfs01/pnx/power_agent')
D = R/'artifacts/qwen35_remote_only_round592_20261114'
base.D = D/'pool'
base.HOSTS = [f'http://109.22.128.{n}:18600' for n in (153,155,140,154)]
OriginalPool = base.Pool


class Pool(OriginalPool):
    def __init__(self, client):
        super().__init__(client)
        self.nodes = {u:self.nodes[u] for u in base.HOSTS}

    async def monitor(self):
        while True:
            results = await asyncio.gather(*(self.probe(u) for u in self.nodes),return_exceptions=True)
            for u,result in zip(self.nodes,results):
                if isinstance(result,BaseException):
                    self.nodes[u]['ready']=False
            value = dict(at=time.time(),model=base.MODEL,per_host_cap=12,local_fallback=False,nodes=self.nodes)
            p=base.D/'status.json';t=p.with_suffix('.tmp592')
            t.write_text(json.dumps(value,indent=2));t.replace(p)
            await asyncio.sleep(5)

    async def acquire(self, excluded, skills=False):
        while True:
            available=[u for u,x in self.nodes.items() if x['ready'] and x['active']<12 and u not in excluded]
            if available:
                url=min(available,key=lambda u:(self.nodes[u]['active'],self.nodes[u]['last_used']))
                self.nodes[url]['active']+=1
                self.nodes[url]['last_used']=time.monotonic()
                return url,None
            if excluded and any(self.nodes[u]['ready'] for u in excluded):
                excluded.clear()
            # All four down: retain the request in the remote queue.
            await asyncio.sleep(.25)


base.Pool=Pool

if __name__=='__main__':
    app=web.Application(client_max_size=128*1024*1024)
    app.cleanup_ctx.append(base.lifetime)
    app.router.add_route('*','/{path:.*}',base.forward)
    web.run_app(app,host='127.0.0.1',port=18622,access_log=None)
