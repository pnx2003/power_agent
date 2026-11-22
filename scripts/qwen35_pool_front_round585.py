"""Keep the established endpoint while its independently owned pool keeps running."""
from aiohttp import ClientSession, ClientTimeout, web

SKIP={'host','connection','transfer-encoding','content-length','content-encoding'}


async def lifetime(app):
    async with ClientSession(trust_env=False,timeout=ClientTimeout(total=None,sock_connect=3,sock_read=7200)) as client:
        app['client']=client
        yield


async def forward(request):
    async with request.app['client'].request(request.method,'http://127.0.0.1:18619'+request.path_qs,
            data=await request.read(),headers={k:v for k,v in request.headers.items() if k.lower() not in SKIP}) as response:
        return web.Response(status=response.status,body=await response.read(),
            headers={k:v for k,v in response.headers.items() if k.lower() not in SKIP})


if __name__=='__main__':
    app=web.Application(client_max_size=128*1024*1024)
    app.cleanup_ctx.append(lifetime)
    app.router.add_route('*','/{path:.*}',forward)
    web.run_app(app,host='127.0.0.1',port=18618,access_log=None)
