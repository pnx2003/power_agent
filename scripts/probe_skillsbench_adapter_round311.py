"""Reproduce multi-turn native tool use without changing the running sweep."""
import asyncio
import json
import sys
from pathlib import Path

import httpx

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts import skillsbench_official_gateway_round310 as gateway
from power_agent.responses_compat_round310 import chat_request, response_object

D = ROOT / 'artifacts/skillsbench_adapter_audit_round311_20261019'
D.mkdir(exist_ok=True)
gateway.core.DEST = D

TOOLS = [
    dict(type='function', name='Read', description='Read a file.',
         parameters=dict(type='object', properties=dict(file_path=dict(type='string')), required=['file_path'])),
    dict(type='function', name='Write', description='Write a file.',
         parameters=dict(type='object', properties=dict(file_path=dict(type='string'), content=dict(type='string')),
                         required=['file_path', 'content'])),
]


async def main():
    original = gateway.core.physical
    native = []

    async def capture(client, path, payload, audit):
        result = await original(client, path, payload, audit)
        native.append(dict(audit=audit, input_tail=gateway.core.TOKENIZER.decode(payload['input_ids'][-700:]),
                           text=result.get('text'), finish_reason=result['meta_info'].get('finish_reason'),
                           ids=[r[1] for r in result['meta_info']['output_token_logprobs']]))
        return result

    gateway.core.physical = capture
    runs = []
    async with httpx.AsyncClient(trust_env=False, timeout=120) as client:
        for arm in ('base', 'thought05'):
            request = dict(model=gateway.core.MODEL, max_output_tokens=4096, tools=TOOLS,
                           input=[dict(role='user', content='Read /app/input.txt, then use Write to create /app/output.txt with the uppercase version of the input. Do both steps using tools, then reply done.')])
            turns = []
            files = {'/app/input.txt': 'hello world\n'}
            for turn in range(5):
                body = chat_request(request)
                audit = dict(arm=arm, role='main', scenario='isolated-tool-replay', reply_id=f'{arm}-{turn}', requested_model=body['model'])
                token = gateway.backend_context.set(gateway.core.BACKEND)
                try:
                    chat = await gateway.core.manager(client, body, arm, audit)
                finally:
                    gateway.backend_context.reset(token)
                response = response_object(chat, request)
                turns.append(dict(request=body, chat=chat, response=response))
                request['input'].extend(response['output'])
                calls = [item for item in response['output'] if item['type'] == 'function_call']
                for call in calls:
                    args = json.loads(call['arguments'])
                    if call['name'] == 'Read':
                        output = files.get(args['file_path'], 'File not found')
                    elif call['name'] == 'Write':
                        files[args['file_path']] = args['content']
                        output = 'File written successfully'
                    else:
                        output = 'Unknown tool'
                    request['input'].append(dict(type='function_call_output', call_id=call['call_id'], output=output))
                if not calls:
                    break
            run = dict(arm=arm, turns=turns, files=files)
            runs.append(run)
            print(json.dumps(dict(arm=arm, turns=len(turns), files=files, last_message=turns[-1]['chat']['choices'][0]['message']), ensure_ascii=False), flush=True)
    (D / 'isolated_replay.json').write_text(json.dumps(dict(runs=runs, native=native), ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    asyncio.run(main())
