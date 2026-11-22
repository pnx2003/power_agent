"""Use temporary Qwen3.6 servers for the existing AutomationBench queues."""
import asyncio
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from aiohttp import ClientError, ClientSession, ClientTimeout, web

R = Path('/cpfs01/pnx/power_agent')
D = Path(os.environ.get('QWEN36_POOL_DIRECTORY', str(R/'artifacts/qwen36_remote_pool_round576_20261112')))
LOCAL = 'http://127.0.0.1:18612'
PUBLIC = os.environ.get('QWEN36_POOL_ENDPOINT', 'http://127.0.0.1:18614')
LOCAL_SLOTS = R/'artifacts/qwen36_skills_phase_round560_20261110/local_request_slots'
JOBS = R/'artifacts/qwen36_automation_full_round571_20261110/jobs'
PY = R/'artifacts/clawarena_team_env_round305/bin/python'
MODEL = 'Qwen/Qwen3.6-35B-A3B'
REMOTE_HOSTS = ['109.22.128.162', '109.22.128.149', '109.22.128.150', '109.22.128.159']
SKIP = {'host', 'connection', 'transfer-encoding', 'content-length'}


class Pool:
    def __init__(self):
        self.ready = {}
        self.active = {}
        self.calls = {}
        self.failures = {}
        self.host_status = {}
        self.moves = {}
        self.children = []
        self.last = ''
        previous = D/'status.json'
        if previous.exists():
            value = json.loads(previous.read_text())
            self.calls = value.get('completed_calls', {})
            self.failures = value.get('failures', {})

    def hosts(self):
        config = D/'hosts.json'
        return json.loads(config.read_text())['hosts'] if config.exists() else REMOTE_HOSTS

    def save(self):
        value = dict(at=time.time(), phase='serving' if self.ready else 'waiting_for_remotes',
                     hosts=self.host_status, ready=self.ready, active=self.active,
                     completed_calls=self.calls, failures=self.failures, gateways=self.moves,
                     local_fallback=LOCAL, pool_endpoint=PUBLIC)
        tmp = D/'status.tmp'
        tmp.write_text(json.dumps(value, indent=2))
        tmp.replace(D/'status.json')

    async def probe_host(self, host, client):
        previous = next((e for e in self.ready if host in e), None)
        ports = [int(previous.rsplit(':', 1)[1])] if previous else [8000, 18610, 30000, 18600]
        for port in ports:
            endpoint = f'http://{host}:{port}'
            try:
                async with client.get(endpoint+'/v1/models', timeout=ClientTimeout(total=5)) as res:
                    res.raise_for_status()
                    data = await res.json()
                models = [x['id'] for x in data.get('data', [])]
                served = next((m for m in models if 'qwen3.6-35b-a3b' in m.lower()), None)
                if served is None:
                    self.host_status[host] = dict(phase='waiting_for_qwen36_model', checked_at=time.time())
                    continue
                if endpoint not in self.ready:
                    body = dict(model=served, messages=[dict(role='user', content='Reply READY.')],
                                max_tokens=16, temperature=0,
                                chat_template_kwargs=dict(enable_thinking=False))
                    async with client.post(endpoint+'/v1/chat/completions', json=body,
                                           timeout=ClientTimeout(total=120)) as res:
                        res.raise_for_status()
                        proof = await res.json()
                    if not proof.get('choices'):
                        raise ValueError('Missing generation')
                    async with client.post(endpoint+'/generate', json=dict(text='Reply READY.',
                            sampling_params=dict(max_new_tokens=4, temperature=0), return_logprob=True),
                            timeout=ClientTimeout(total=120)) as res:
                        res.raise_for_status()
                        native = await res.json()
                    if not native.get('meta_info', {}).get('output_token_logprobs'):
                        raise ValueError('Native token probabilities unavailable')
                    with (D/'readiness_events.jsonl').open('a') as out:
                        out.write(json.dumps(dict(at=time.time(), endpoint=endpoint,
                                                  model=served, generation_verified=True))+'\n')
                self.ready[endpoint] = served
                self.host_status[host] = dict(phase='ready', endpoint=endpoint, model=served,
                                              checked_at=time.time(), generation_verified=True)
                return
            except Exception as error:
                self.ready.pop(endpoint, None)
                self.host_status[host] = dict(phase='waiting', checked_at=time.time(),
                                              error=type(error).__name__)

    async def monitor(self, client):
        while True:
            await asyncio.gather(*(self.probe_host(host, client) for host in self.hosts()))
            self.save()
            await asyncio.sleep(30)

    async def claim_local(self):
        while True:
            for index in range(12):
                handle = (LOCAL_SLOTS/f'host_0_{index}').open('a')
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return handle
                except BlockingIOError:
                    handle.close()
            await asyncio.sleep(.1)

    async def forward(self, request):
        raw = await request.read()
        if request.path not in ('/generate', '/v1/chat/completions', '/v1/completions'):
            endpoint = LOCAL
            async with request.app['client'].request(request.method, endpoint+request.path_qs,
                    data=raw, headers={k:v for k,v in request.headers.items() if k.lower() not in SKIP}) as res:
                return web.Response(status=res.status, body=await res.read(),
                                    headers={k:v for k,v in res.headers.items() if k.lower() not in SKIP})
        body = json.loads(raw)
        candidates = sorted(self.ready, key=lambda e:(self.active.get(e, 0), e == self.last))
        for endpoint in [*candidates, LOCAL]:
            handle = None
            prepared = False
            response = None
            payload = dict(body)
            if endpoint == LOCAL:
                handle = await self.claim_local()
            else:
                if self.active.get(endpoint, 0) >= 12:
                    continue
                if request.path != '/generate':
                    payload['model'] = self.ready.get(endpoint, MODEL)
            self.active[endpoint] = self.active.get(endpoint, 0)+1
            self.last = endpoint
            try:
                async with request.app['client'].post(endpoint+request.path_qs, json=payload,
                        headers={k:v for k,v in request.headers.items() if k.lower() not in SKIP}) as res:
                    if res.status >= 500:
                        await res.read()
                        raise ConnectionError('Backend unavailable')
                    headers = {k:v for k,v in res.headers.items() if k.lower() not in SKIP}
                    if not body.get('stream'):
                        output = await res.read()
                        response = web.Response(status=res.status, body=output, headers=headers)
                    else:
                        response = web.StreamResponse(status=res.status, headers=headers)
                        await response.prepare(request)
                        prepared = True
                        async for chunk in res.content.iter_any():
                            await response.write(chunk)
                        await response.write_eof()
                    self.calls[endpoint] = self.calls.get(endpoint, 0)+1
                    return response
            except (ClientError, ConnectionError, OSError, asyncio.TimeoutError):
                self.failures[endpoint] = self.failures.get(endpoint, 0)+1
                if endpoint != LOCAL:
                    self.ready.pop(endpoint, None)
                if prepared or endpoint == LOCAL:
                    raise
            finally:
                self.active[endpoint] -= 1
                if handle is not None:
                    handle.close()
                self.save()
        raise web.HTTPServiceUnavailable()

    async def move_gateway(self, name):
        folder = JOBS/name
        old_state = folder/'gateway_takeover_supervisor573.json'
        state = json.loads(old_state.read_text())
        watch_pid = state['child_pid']
        command = (Path(f'/proc/{watch_pid}/cmdline').read_bytes().decode().split('\0'))
        owner = int(command[command.index('--owner')+1])
        gateway = None
        for entry in Path('/proc').glob('[0-9]*/stat'):
            try:
                fields = entry.read_text().rsplit(')', 1)[1].split()
                if int(fields[1]) == watch_pid and fields[0] != 'Z':
                    gateway = int(entry.parent.name)
                    break
            except (FileNotFoundError, ProcessLookupError):
                pass
        if gateway is None:
            raise RuntimeError('Gateway child not found')
        environment = dict(item.decode().split('=', 1) for item in
                           Path(f'/proc/{gateway}/environ').read_bytes().split(b'\0') if b'=' in item)
        for key in list(environment):
            if key.lower() in ('http_proxy', 'https_proxy', 'all_proxy'):
                environment.pop(key)
        file = Path(environment['RESEARCH_JOB_FILE'])
        config = json.loads(file.read_text())
        backup = D/(name+'_gateway_before.json')
        if not backup.exists():
            backup.write_text(json.dumps(config, indent=2))
        config.update(endpoint=PUBLIC, endpoints=[PUBLIC], slot_directory=str(D/'gateway_slots'),
                      endpoint_caps538={PUBLIC:12})
        (D/'gateway_slots').mkdir(exist_ok=True)
        tmp = file.with_suffix('.remote576.tmp')
        tmp.write_text(json.dumps(config, indent=2))
        tmp.replace(file)
        self.moves[name] = dict(phase='draining_existing_gateway', old_pid=gateway,
                               owner=owner, at=time.time())
        self.save()
        os.kill(gateway, signal.SIGTERM)
        # Uvicorn closes its listener first and lets existing requests finish.
        # Replace the listener immediately; the old supervisor owns the drain.
        port = int(environment['RESEARCH_GATEWAY_PORT'])
        while True:
            try:
                _, writer = await asyncio.open_connection('127.0.0.1', port)
                writer.close()
                await writer.wait_closed()
            except OSError:
                break
            await asyncio.sleep(.2)
        with (D/(name+'_gateway.log')).open('ab') as log:
            child = subprocess.Popen([str(PY), str(R/'scripts/process_supervisor_round457.py'),
                '--state', str(D/(name+'_gateway_supervisor.json')), '--', str(PY),
                str(R/'scripts/gateway_owner_watch_round573.py'), '--owner', str(owner), '--',
                str(PY), '-u', str(R/'scripts/automation_gateway_round567.py')],
                cwd=R, env=environment, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        self.children.append(child)
        self.moves[name] = dict(phase='assigned_to_remote_pool', owner=owner,
                               supervisor_pid=child.pid, old_draining_pid=gateway, at=time.time())
        self.save()

    async def assign(self):
        while not self.ready:
            await asyncio.sleep(5)
        await asyncio.gather(*(self.move_gateway(name) for name in ['precision_mild', 'thought_diversity']))
        while True:
            for child in self.children:
                child.poll()
            self.save()
            await asyncio.sleep(30)


async def lifecycle(app):
    pool = app['pool']
    async with ClientSession(trust_env=False, timeout=ClientTimeout(total=None, sock_connect=10,
                                                                  sock_read=7200)) as client:
        app['client'] = client
        tasks = [asyncio.create_task(pool.monitor(client))]
        if os.environ.get('QWEN36_POOL_ASSIGN', '1') == '1':
            tasks.append(asyncio.create_task(pool.assign()))
        def report(task):
            if not task.cancelled() and task.exception():
                (D/'needs_attention.json').write_text(json.dumps(dict(at=time.time(),
                                                       error=str(task.exception())), indent=2))
        for task in tasks:
            task.add_done_callback(report)
        yield
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == '__main__':
    for key in list(os.environ):
        if key.lower() in ('http_proxy', 'https_proxy', 'all_proxy'):
            os.environ.pop(key)
    D.mkdir(parents=True, exist_ok=True)
    app = web.Application(client_max_size=128*1024*1024)
    app['pool'] = Pool()
    app.cleanup_ctx.append(lifecycle)
    app.router.add_route('*', '/{path:.*}', app['pool'].forward)
    web.run_app(app, host='127.0.0.1', port=int(PUBLIC.rsplit(':', 1)[1]), access_log=None)
