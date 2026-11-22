"""Exercise the live Responses route with LiteLLM's actual history layout."""
import asyncio
import collections
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from scripts import skillsbench_official_gateway_round310 as gateway


class Request:
    def __init__(self, body):
        self.body = body

    async def json(self):
        return self.body


class GatewayHistoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_fallback_keeps_exact_assistant_history_for_both_arms(self):
        for arm in ('base','thought05'):
            forwarded=[]
            call=dict(id='fallback-read',type='function',function=dict(name='Read',arguments='{"file_path":"/app/input.txt"}'))
            completion=dict(id='fallback',object='chat.completion',created=1,model=gateway.core.MODEL,
                choices=[dict(index=0,finish_reason='tool_calls',message=dict(role='assistant',
                    content='Reading now.',reasoning_content='Inspect first.',tool_calls=[call]))],
                usage=dict(prompt_tokens=20,completion_tokens=10,total_tokens=30))
            class Client:
                async def __aenter__(self):return self
                async def __aexit__(self,*args):pass
                async def post(self,url,json):
                    forwarded.append((url,json))
                    class Response:
                        status_code=200
                        def json(self):return completion
                    return Response()
            first=dict(input=[dict(role='user',content='Read the input.')],tools=[])
            replay=dict(input=[dict(role='user',content='Read the input.'),
                dict(type='function_call',call_id='fallback-read',name='Read',arguments='{"file_path":"/app/input.txt"}'),
                dict(role='assistant',content=[dict(type='output_text',text='Inspect first.'),
                                              dict(type='output_text',text='Reading now.')]),
                dict(type='function_call_output',call_id='fallback-read',output='data')],tools=[])
            with patch.dict(os.environ,{'SKILLSBENCH_FALLBACK_GATEWAY':'http://legacy'}),patch.object(gateway,'ready_backends',lambda:[]),patch.object(gateway,'assistant_history',{}),patch.object(gateway.httpx,'AsyncClient',lambda **kwargs:Client()),patch.object(gateway.core,'emit'):
                await gateway.responses(arm,'fallback-test',Request(first))
                await gateway.responses(arm,'fallback-test',Request(replay))
            self.assertEqual(forwarded[-1][0],f'http://legacy/{arm}/fallback-test/v1/chat/completions')
            self.assertEqual(forwarded[-1][1]['messages'][1]['reasoning_content'],'Inspect first.')
            self.assertEqual(forwarded[-1][1]['messages'][1]['content'],'Reading now.')
            self.assertEqual(gateway.active[arm],0)

    async def test_five_backends_eight_each_and_forty_first_waits(self):
        backends=['http://local','http://remote149','http://remote162','http://remote139','http://remote159']
        with patch.object(gateway,'ready_backends',lambda:backends),patch.object(gateway,'CAP_PER_BACKEND',8),patch.object(gateway,'backend_active',{}),patch.object(gateway,'backend_peak',{}),patch.object(gateway,'backend_condition',asyncio.Condition()):
            reservations=await asyncio.gather(*(gateway.acquire_backend('base' if i%2 else 'thought05') for i in range(40)))
            self.assertEqual(collections.Counter(reservations),dict.fromkeys(backends,8))
            waiting=asyncio.create_task(gateway.acquire_backend('base'))
            await asyncio.sleep(0)
            self.assertFalse(waiting.done())
            await gateway.release_backend(reservations[0])
            assigned=await asyncio.wait_for(waiting,1)
            self.assertEqual(assigned,reservations[0])
            self.assertEqual(gateway.backend_peak,dict.fromkeys(backends,8))
            for backend in reservations[1:]+[assigned]:await gateway.release_backend(backend)
            self.assertEqual(gateway.backend_active,dict.fromkeys(backends,0))

    async def test_new_readiness_file_is_discovered_and_stale_backend_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            first=root/'backend_readiness.json'
            first.write_text(json.dumps(dict(phase='ready',backend='http://first',checked_at_epoch=time.time())))
            with patch.object(gateway,'DEST',root),patch.dict(os.environ,{'SKILLSBENCH_READINESS_FILES':str(first)}):
                self.assertEqual(set(gateway.ready_backends()),{gateway.core.BACKEND,'http://first'})
                (root/'backend_readiness_new.json').write_text(json.dumps(dict(phase='ready',backend='http://new',checked_at_epoch=time.time())))
                (root/'backend_readiness_stale.json').write_text(json.dumps(dict(phase='ready',backend='http://stale',checked_at_epoch=1)))
                self.assertEqual(set(gateway.ready_backends()),{gateway.core.BACKEND,'http://first','http://new'})
                with patch.dict(os.environ,{'SKILLSBENCH_BACKEND_ALLOWLIST':'http://new'}):
                    self.assertEqual(gateway.ready_backends(),['http://new'])

    async def test_reply_history_survives_litellm_round_trip_for_both_arms(self):
        for arm in ('base', 'thought05'):
            seen = []

            async def manager(client, body, selected_arm, audit):
                seen.append(body)
                call = dict(id='read-1',type='function',function=dict(name='Read',arguments='{"file_path":"/app/input.txt"}'))
                return dict(id='completion',object='chat.completion',created=1,model=gateway.core.MODEL,
                            choices=[dict(index=0,finish_reason='tool_calls',message=dict(role='assistant',
                                content='Reading now.',reasoning_content='Inspect the input before writing.',tool_calls=[call]))],
                            usage=dict(prompt_tokens=20,completion_tokens=10,total_tokens=30))

            first = dict(input=[dict(role='user',content='Read the input and create the output.')],tools=[])
            replay = dict(input=[dict(role='user',content='Read the input and create the output.'),
                dict(type='function_call',call_id='read-1',name='Read',arguments='{"file_path":"/app/input.txt"}'),
                dict(role='assistant',content=[dict(type='output_text',text='Inspect the input before writing.'),
                                              dict(type='output_text',text='Reading now.')]),
                dict(type='function_call_output',call_id='read-1',output='file contents')],tools=[])
            with patch.object(gateway,'assistant_history',{}),patch.object(gateway.core,'manager',manager),patch.object(gateway.core,'emit'):
                response = await gateway.responses(arm,'history-test',Request(first))
                self.assertEqual(json.loads(response.body)['output'][-1]['call_id'],'read-1')
                await gateway.responses(arm,'history-test',Request(replay))
            messages = seen[-1]['messages']
            self.assertEqual([m['role'] for m in messages],['user','assistant','tool'])
            self.assertEqual(messages[1]['reasoning_content'],'Inspect the input before writing.')
            self.assertEqual(messages[1]['content'],'Reading now.')
            self.assertEqual(messages[1]['tool_calls'][0]['id'],'read-1')


if __name__=='__main__':
    unittest.main()
