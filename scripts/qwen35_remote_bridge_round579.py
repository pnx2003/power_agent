"""Cap all supplemental remote inference at twelve physical requests."""
import asyncio
import os
from aiohttp import web, ClientSession, ClientTimeout

SKIP = {'host', 'connection', 'transfer-encoding', 'content-length'}
UPSTREAM = os.environ.get('POWER_REMOTE_UPSTREAM', 'http://109.22.128.162:18600').rstrip('/')


async def lifetime(app):
    async with ClientSession(trust_env=False, timeout=ClientTimeout(total=None, sock_connect=5, sock_read=7200)) as client:
        app['client'] = client
        app['slots'] = asyncio.Semaphore(12)
        yield


async def forward(request):
    body = await request.read()
    async with request.app['slots']:
        async with request.app['client'].request(request.method, UPSTREAM+request.path_qs,
                data=body, headers={k:v for k,v in request.headers.items() if k.lower() not in SKIP}) as response:
            data = await response.read()
            return web.Response(status=response.status, body=data,
                                headers={k:v for k,v in response.headers.items() if k.lower() not in SKIP})


if __name__ == '__main__':
    import os
    for key in list(os.environ):
        if key.lower() in ('http_proxy','https_proxy','all_proxy'):
            os.environ.pop(key)
    app = web.Application(client_max_size=128*1024*1024)
    app.cleanup_ctx.append(lifetime)
    app.router.add_route('*', '/{path:.*}', forward)
    web.run_app(app, host='127.0.0.1', port=18618, access_log=None)
