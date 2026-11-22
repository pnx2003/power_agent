"""Exercise corrected Responses, flattened history and Claude exit-code feedback."""
import asyncio
import json
import os
from pathlib import Path
import sys

import httpx

ROOT = Path('/cpfs01/pnx/power_agent')
DEST = ROOT / 'artifacts/skillsbench_harness_probe_round322'
DEST.mkdir(exist_ok=True)
os.environ['SKILLSBENCH_RUN_DIR'] = str(DEST)
os.environ['SKILLSBENCH_BACKEND_ALLOWLIST'] = 'http://127.0.0.1:18610'
os.environ['SKILLSBENCH_CONCURRENCY_PER_BACKEND'] = '1'
sys.path.insert(0, str(ROOT))
from scripts import skillsbench_official_gateway_round310 as gateway


async def main():
    results = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway.app),
                                base_url='http://probe', timeout=120) as client:
        for arm in ('base', 'thought05'):
            body = dict(model=gateway.core.MODEL, max_output_tokens=2048,
                instructions='Use the Bash tool as instructed, one command per reply.',
                tools=[dict(type='function', name='Bash', description='Execute a shell command.',
                    parameters=dict(type='object', properties=dict(command=dict(type='string')),
                                    required=['command']))],
                input=[dict(role='user', content='First use Bash to run false. After seeing that failure, '
                       'use Bash to run printf recovered. Then reply done.')])
            replies = []
            for turn in range(4):
                response = await client.post(f'/{arm}/wire-probe/v1/responses', json=body)
                response.raise_for_status()
                data = response.json()
                calls = [item for item in data['output'] if item['type'] == 'function_call']
                replies.append(dict(turn=turn, response=data))
                if not calls:
                    break
                # Actual LiteLLM layout: function calls then flattened thinking
                # and visible text in one assistant message, with no is_error.
                body['input'].extend(calls)
                texts = []
                for item in data['output']:
                    if item['type'] == 'reasoning':
                        texts.extend(p['text'] for p in item['summary'])
                    elif item['type'] == 'message':
                        texts.extend(p['text'] for p in item['content'])
                body['input'].append(dict(role='assistant', content=[
                    dict(type='output_text', text=text) for text in texts]))
                body['input'].extend(dict(type='function_call_output', call_id=call['call_id'],
                    output='Exit code 1' if turn == 0 else 'recovered') for call in calls)
            assert len(replies) >= 3, (arm, 'Expected failure, recovery, and success turns')
            results.append(dict(arm=arm, replies=replies))
            print(json.dumps(dict(arm=arm, turns=len(replies),
                usages=[r['response']['usage'] for r in replies])), flush=True)
    stages = [json.loads(line) for line in (DEST/'sampling_stages.jsonl').read_text().splitlines()]
    physical = [json.loads(line) for line in (DEST/'physical_calls.jsonl').read_text().splitlines()]
    for record in stages:
        first = next(r for r in physical if r['reply_id'] == record['reply_id'])
        assert record['logical_usage']['prompt_tokens'] == first['usage']['prompt_tokens']
    method = [r for r in stages if r['arm'] == 'thought05']
    assert [r['recovery'] for r in method[:3]] == [False, True, False]
    assert method[1]['stages'][0]['phase'] == 'recovery_thought'
    assert method[1]['stages'][0]['parameters']['presence_penalty'] == .5
    assert method[1]['stages'][-1]['phase'] == 'action'
    assert method[1]['stages'][-1]['parameters']['temperature'] == .6
    (DEST/'result.json').write_text(json.dumps(dict(passed=True, results=results),
                                             ensure_ascii=False, indent=2)+'\n')
    print('LIVE_WIRE_PROBE_PASSED', flush=True)


if __name__ == '__main__':
    asyncio.run(main())
