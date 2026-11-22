"""Keep the established local endpoint while the model serves on four GPUs."""
import os
import asyncio
import json
import uuid
from aiohttp import web, ClientSession, ClientTimeout

BACKEND=os.environ.get('POWER_AGENT_BACKEND_URL','http://127.0.0.1:18611').rstrip('/')

async def session(app):
    app['client']=ClientSession(trust_env=False,timeout=ClientTimeout(total=None,sock_connect=30,sock_read=7200))
    yield
    await app['client'].close()

async def forward(request):
    skip={'host','connection','transfer-encoding','content-length'}
    headers={k:v for k,v in request.headers.items() if k.lower() not in skip}
    body=await request.read()
    rid=None
    if request.method=='POST' and request.path=='/generate':
        payload=json.loads(body)
        rid=payload.get('rid')
        if rid is None:
            rid='local-proxy-'+uuid.uuid4().hex
            payload['rid']=rid
            body=json.dumps(payload).encode()
    try:
        async with request.app['client'].request(request.method,
            BACKEND+request.path_qs,headers=headers,data=body) as upstream:
            response=web.StreamResponse(status=upstream.status,headers={k:v for k,v in upstream.headers.items() if k.lower() not in skip})
            await response.prepare(request)
            async for chunk in upstream.content.iter_any():
                await response.write(chunk)
            await response.write_eof()
            return response
    except (asyncio.CancelledError, ConnectionError):
        if rid is not None:
            async def abort():
                async with request.app['client'].post(BACKEND+'/abort_request',
                    json={'rid':rid},timeout=ClientTimeout(total=10)) as reply:
                    await reply.read()
            try:
                await asyncio.shield(abort())
            except (OSError, asyncio.TimeoutError):
                pass
        raise

app=web.Application(client_max_size=128*1024*1024)
app.cleanup_ctx.append(session)
app.router.add_route('*','/{path:.*}',forward)
if __name__=='__main__':
    web.run_app(app,host='0.0.0.0',port=18610,access_log=None,handler_cancellation=True)
