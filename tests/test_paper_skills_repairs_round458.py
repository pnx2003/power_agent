import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from jsonschema import validate,ValidationError

from power_agent.paper_io_round458 import action_schema,conversation_key
from power_agent.sentry_chat_round400 import SentryChat
from power_agent.sentry_paper_round400 import Playbook


def messages(count):
    result=[dict(role='user',content='Inspect files')]
    for i in range(count):
        result.extend([dict(role='assistant',tool_calls=[dict(id=f'c{i}',type='function',function=dict(name='Read',arguments='{"path":"x"}'))]),
            dict(role='tool',tool_call_id=f'c{i}',content=f'file {i}')])
    return result


def test_sentry_keeps_observed_cycles_across_sdk_compaction(tmp_path):
    async def run():
        async def call(payload,role):
            return dict(choices=[dict(finish_reason='stop',message=dict(content=json.dumps(dict(intervention_needed=False,
                failure_type='no_failure',retrieval_labels=[],local_evidence=[],diagnosis='Progress.'))))],usage={})
        chat=SentryChat('Inspect files',[],Playbook(tmp_path/'book.json'),call,lambda e:None)
        original=messages(3);await chat.prepare(original)
        compact=[original[0]]+original[-2:]+messages(4)[-2:]
        await chat.prepare(compact)
        assert chat.observed==4
        assert chat.history.restorations==1
        assert chat.actor_messages(compact)==messages(4)
    asyncio.run(run())


def test_task_identity_survives_changed_compaction_summary():
    job=dict(benchmark='skillsbench');audit=dict(scenario='some-task')
    assert conversation_key(job,dict(messages=messages(2)),audit)==conversation_key(job,
        dict(messages=[dict(role='user',content='Compacted continuation summary')]+messages(2)[-2:]),audit)


def test_gwa_schema_uses_the_actual_benchmark_tools():
    tools=[dict(type='function',function=dict(name='Read',parameters=dict(type='object',
        properties=dict(path=dict(type='string')),required=['path'])))];schema=action_schema(tools)
    validate(dict(tool_calls=[dict(name='Read',arguments=dict(path='x'))]),schema)
    for call in [dict(name='Invented',arguments=dict(path='x')),dict(name='Read',arguments=dict(path=3))]:
        with pytest.raises(ValidationError):validate(dict(tool_calls=[call]),schema)


def test_gwa_images_stay_in_the_multimodal_channel():
    from power_agent.paper_io_round458 import multimodal_context
    image='data:image/png;base64,actual-public-image'
    original=[dict(role='tool',content=[dict(type='text',text='Image observed'),dict(type='image',image=image)])]
    context,images=multimodal_context(original)
    assert images==[image]
    assert image not in json.dumps(context)
    assert 'Public image 1 attached' in json.dumps(context)
    assert original[0]['content'][1]['image']==image


def test_six_request_lane_caps_physical_calls_without_changing_payload():
    from scripts.mixed_request_lanes_round458 import application,stats
    async def run():
        received=[]
        async def backend(request):
            received.append(json.loads(request.content));await asyncio.sleep(.02)
            return httpx.Response(200,json={'ok':True})
        app=application(dict(host='test',lane='skills',cap=6,backend='http://backend'))
        app.state.client=httpx.AsyncClient(transport=httpx.MockTransport(backend))
        payload=dict(messages=[dict(role='user',content='task')],temperature=.6)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://lane') as client:
            responses=await asyncio.gather(*(client.post('/v1/chat/completions',json=payload) for _ in range(20)))
        assert all(r.status_code==200 for r in responses)
        assert stats['test:skills']['peak']==6
        assert received==[payload]*20
        await app.state.client.aclose()
    asyncio.run(run())


def test_recovery_uses_public_errors_and_distinguishes_read_content_from_failure():
    from power_agent import progress_sampling_round355 as sampling
    from power_agent.skills_recovery_round458 import install
    install(sampling)
    controller=sampling.ProgressController('skills_causal458')
    controller.observe(True,[json.dumps(dict(name='Read',arguments={}))],'FAILED test_example\nAssertionError: expected')
    assert not controller.remaining
    controller.observe(True,[json.dumps(dict(name='Bash',arguments={}))],'Traceback\nSyntaxError: invalid syntax')
    assert controller.remaining
    assert controller.parameters(False)[0]['temperature']<=.2
    for _ in range(3):controller.observe(False,[json.dumps(dict(name='Read',arguments={'path':'x'}))],'same content')
    assert controller.active_kind=='loop'
    assert controller.parameters(True)[0]['temperature']>.6
