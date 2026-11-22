from contextlib import asynccontextmanager

import httpx
from fastapi.testclient import TestClient

from scripts import temporary_qwen_proxy_round415 as proxy


def test_native_request_falls_back_without_changing_payload(monkeypatch,tmp_path):
    preferred='http://temporary.invalid:18600'
    posts=[];claims=[]
    body={'input_ids':[1,2,3],'sampling_params':{'temperature':0.8,'sampling_seed':222}}
    def transport(request):
        if request.url.path=='/model_info':
            return httpx.Response(200,json={'model_path':'/models/Qwen3.5-35B-A3B'})
        posts.append((str(request.url),request.read()))
        if request.url.host=='temporary.invalid':raise httpx.ConnectError('host stopped')
        return httpx.Response(200,json={'text':'ok','meta_info':{'completion_tokens':1}})
    original=httpx.AsyncClient
    monkeypatch.setattr(proxy.httpx,'AsyncClient',lambda **kw:original(**kw,transport=httpx.MockTransport(transport)))
    @asynccontextmanager
    async def slot(endpoint,*args):
        claims.append(endpoint);yield
    monkeypatch.setattr(proxy,'native_request_slot',slot)
    monkeypatch.setattr(proxy,'ROOT',tmp_path)
    app=proxy.application(preferred,18699)
    with TestClient(app) as client:
        response=client.post('/generate',json=body)
        assert response.status_code==200 and response.json()['text']=='ok'
        status=client.get('/proxy_status').json()
        assert status['successful']=={proxy.LOCAL:1}
    assert claims==[preferred,proxy.LOCAL]
    assert len(posts)==2 and posts[0][1]==posts[1][1]
    assert posts[1][0]==proxy.LOCAL+'/generate'


def test_ephemeral_routes_keep_skills_local_and_sentry_order(monkeypatch,tmp_path):
    import json
    from power_agent import qwen_two_node_round411 as routing
    path=tmp_path/'routing.json'
    choices=['http://127.0.0.1:18647','http://127.0.0.1:18668']
    path.write_text(json.dumps({'paper_terminal_endpoints':{'gwa_author':choices,'sentry_author':choices}}))
    monkeypatch.setattr(routing,'ROUTE',path)
    job=dict(endpoint='http://109.22.128.147:18600',policy='gwa_author',tasks=['z','a'],seed=111)
    skills=routing.job_routes(dict(job,benchmark='skillsbench'))
    assert skills['endpoint']==routing.LOCAL and skills['tasks']==['z','a']
    tb=routing.job_routes(dict(job,benchmark='terminalbench'))
    assert tb['concurrency']==12 and tb['environment_preparation_limit']==24
    assert set(tb['tasks'])=={'z','a'} and tb['seed']==111
    stream=routing.job_routes(dict(job,benchmark='terminalbench',policy='sentry_author',
                                  id='tb_stream1',concurrency=1))
    assert stream['tasks']==['z','a'] and stream['concurrency']==1
    assert stream['endpoints']==[choices[1]]
