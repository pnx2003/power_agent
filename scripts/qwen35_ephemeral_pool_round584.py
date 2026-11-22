"""A stable native endpoint over short-lived, same-model Qwen3.5 replicas."""
import asyncio
import json
import os
import time
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, web

R = Path('/cpfs01/pnx/power_agent')
D = Path(os.environ.get('POWER_POOL_STATE_DIR',str(R/'artifacts/qwen35_ephemeral_pool_round584_20261113')))
MODEL = 'Qwen/Qwen3.5-35B-A3B'
SKIP = {'host','connection','transfer-encoding','content-length','content-encoding'}
HOSTS = [f'http://109.22.128.{n}:18600' for n in [153,155,140,154,161,160]]
LOCAL = 'http://127.0.0.1:18612'


class Pool:
    def __init__(self, client):
        self.client = client
        self.nodes = {url:dict(ready=False,active=0,completed=0,failures=0,last_used=0) for url in HOSTS+[LOCAL]}
        # The local service already passed native-generation verification.
        # Do not queue new probe generations behind its full Automation batch.
        verified = R/'artifacts/qwen35_latest_transfer_round578_20261112/model_verified.json'
        if verified.exists() and json.loads(verified.read_text()).get('model')==MODEL:
            self.nodes[LOCAL]['native_verified'] = True
        self.rids = {}

    async def probe(self, url):
        row = self.nodes[url]
        try:
            async with self.client.get(url+'/v1/models',timeout=ClientTimeout(total=3)) as response:
                response.raise_for_status()
                assert any(x['id']==MODEL for x in (await response.json())['data'])
            if not row.get('native_verified'):
                body = dict(text='Reply READY.',sampling_params=dict(max_new_tokens=4,temperature=0),return_logprob=True)
                async with self.client.post(url+'/generate',json=body,timeout=ClientTimeout(total=60)) as response:
                    response.raise_for_status()
                    assert (await response.json()).get('meta_info',{}).get('output_token_logprobs')
                row['native_verified'] = True
            row['ready'] = True
        except (Exception, asyncio.TimeoutError):
            row['ready'] = False

    async def monitor(self):
        while True:
            await asyncio.gather(*(self.probe(url) for url in self.nodes))
            p = D/'status.json'
            t = p.with_suffix('.tmp584')
            t.write_text(json.dumps(dict(at=time.time(),model=MODEL,per_host_cap=12,nodes=self.nodes),indent=2))
            t.replace(p)
            await asyncio.sleep(5)

    async def acquire(self, excluded, skills=False):
        import fcntl
        while True:
            ready = [u for u in HOSTS if self.nodes[u]['ready'] and u not in excluded]
            available = [u for u in ready if self.nodes[u]['active']<12]
            if available:
                # Live SkillsBench requests prefer 160; TB/Claw prefer the five
                # ephemeral replicas. Both groups can spill to the other group.
                url = min(available,key=lambda u:(u!=HOSTS[-1] if skills else u==HOSTS[-1],self.nodes[u]['active'],self.nodes[u]['last_used']))
                self.nodes[url]['active'] += 1
                self.nodes[url]['last_used'] = time.monotonic()
                return url,None
            if not ready and LOCAL not in excluded and self.nodes[LOCAL]['ready']:
                slots = R/'artifacts/qwen35_latest_transfer_round578_20261112/request_slots'
                for i in range(12):
                    handle = (slots/f'host_0_{i}').open('a')
                    try:
                        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        handle.close()
                        continue
                    self.nodes[LOCAL]['active'] += 1
                    return LOCAL,handle
            if excluded and not ready and LOCAL in excluded:
                raise web.HTTPServiceUnavailable(text='No remaining model replica is available')
            await asyncio.sleep(.1)


async def lifetime(app):
    D.mkdir(exist_ok=True)
    async with ClientSession(trust_env=False,timeout=ClientTimeout(total=None,sock_connect=3,sock_read=7200),auto_decompress=True) as client:
        pool = app['pool'] = Pool(client)
        monitor = asyncio.create_task(pool.monitor())
        yield
        monitor.cancel()
        await asyncio.gather(monitor,return_exceptions=True)


async def forward(request):
    pool = request.app['pool']
    if request.path=='/health':
        return web.Response(status=200 if any(x['ready'] for x in pool.nodes.values()) else 503)
    if request.path=='/v1/models':
        return web.json_response(dict(data=[dict(id=MODEL,object='model')]))
    if request.path=='/get_load':
        return web.json_response([dict(num_reqs=sum(x['active'] for x in pool.nodes.values()),
                                      num_waiting_reqs=getattr(pool,'waiting_requests',0))])
    body = await request.read()
    try:
        payload = json.loads(body) if body else {}
    except ValueError:
        payload = {}
    rid = payload.get('rid')
    if request.path=='/abort_request' and rid in pool.rids:
        url = pool.rids[rid]
        async with pool.client.post(url+request.path,data=body,headers={'Content-Type':'application/json'}) as response:
            return web.Response(status=response.status,body=await response.read())
    excluded = set()
    while True:
        url,handle = await pool.acquire(excluded,skills=bool(payload.get('stream')))
        if rid:
            pool.rids[rid] = url
        started = time.monotonic()
        try:
            async def read_replica():
                async with pool.client.request(request.method,url+request.path_qs,data=body,
                        headers={k:v for k,v in request.headers.items() if k.lower() not in SKIP}) as response:
                    data = await response.read()
                    if response.status>=500:
                        raise RuntimeError(f'Replica returned HTTP {response.status}')
                    return web.Response(status=response.status,body=data,
                        headers={k:v for k,v in response.headers.items() if k.lower() not in SKIP})
            transfer = asyncio.create_task(read_replica())
            try:
                while not transfer.done():
                    await asyncio.wait({transfer},timeout=5)
                    if not transfer.done() and not pool.nodes[url]['ready']:
                        raise ConnectionError('Replica became unavailable during generation')
                result = await transfer
            finally:
                if not transfer.done():
                    transfer.cancel()
                await asyncio.gather(transfer,return_exceptions=True)
            pool.nodes[url]['completed'] += 1
            return result
        except asyncio.CancelledError:
            raise
        except Exception as error:
            pool.nodes[url]['ready'] = False
            pool.nodes[url]['failures'] += 1
            excluded.add(url)
            with (D/'failover.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(at=time.time(),endpoint=url,path=request.path,
                    error_type=type(error).__name__,seconds=time.monotonic()-started))+'\n')
        finally:
            pool.nodes[url]['active'] -= 1
            if handle is not None:
                handle.close()
            if rid:
                pool.rids.pop(rid,None)


if __name__=='__main__':
    for key in list(os.environ):
        if key.lower() in ('http_proxy','https_proxy','all_proxy'):
            os.environ.pop(key)
    app = web.Application(client_max_size=128*1024*1024)
    app.cleanup_ctx.append(lifetime)
    app.router.add_route('*','/{path:.*}',forward)
    web.run_app(app,host='127.0.0.1',port=int(os.environ.get('POWER_POOL_PORT','18618')),access_log=None)
