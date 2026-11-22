"""Replay the saved dialogue task's first tool return with native diagnostics."""
import asyncio
import json
import sys
from pathlib import Path

import httpx

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts import skillsbench_official_gateway_round310 as gateway
from scripts.probe_skillsbench_adapter_round311 import TOOLS
from power_agent.responses_compat_round310 import chat_request

D = ROOT / 'artifacts/skillsbench_adapter_audit_round311_20261019'
gateway.core.DEST = D


async def main():
    artifacts = ROOT / 'artifacts/skillsbench_official_round310_20261019/trials/thought05/dialogue-parser/attempt1/artifacts'
    atif = json.loads(next(artifacts.rglob('atif.json')).read_text())
    trajectory = [json.loads(s) for s in next(artifacts.rglob('acp_trajectory.jsonl')).read_text().splitlines()]
    user = next(s['message'] for s in atif['steps'] if s['source'] == 'user')
    agent = next(s for s in atif['steps'] if s['source'] == 'agent')
    result = next(s for s in trajectory if s['type'] == 'tool_call')
    output = '\n'.join(c['content'].get('text', '') for c in result['content'] if c['type'] == 'content')
    records = []
    original = gateway.core.physical

    async def capture(client, path, payload, audit):
        data = await original(client, path, payload, audit)
        records.append(dict(audit=audit, text=data.get('text'), finish_reason=data['meta_info'].get('finish_reason'),
                            input_tail=gateway.core.TOKENIZER.decode(payload['input_ids'][-600:])))
        return data

    gateway.core.physical = capture
    responses = []
    async with httpx.AsyncClient(trust_env=False, timeout=120) as client:
        for keep_reasoning in (True, False):
            items = [dict(role='user', content=user)]
            if keep_reasoning:
                items.append(dict(type='reasoning', summary=[dict(type='summary_text', text=agent['reasoning_content'])]))
            items.extend([dict(role='assistant', content=agent['message']),
                          dict(type='function_call', call_id='read_script', name='Read', arguments='{"file_path":"/app/script.txt"}'),
                          dict(type='function_call_output', call_id='read_script', output=output)])
            body = chat_request(dict(input=items, tools=TOOLS, max_output_tokens=6000))
            response = await gateway.core.manager(client, body, 'base', dict(arm='base', role='main', scenario='dialogue-history-replay', reply_id=str(keep_reasoning)))
            responses.append(dict(keep_reasoning=keep_reasoning, response=response))
            msg = response['choices'][0]['message']
            print(json.dumps(dict(keep_reasoning=keep_reasoning, tool_calls=len(msg.get('tool_calls') or []),
                                  finish=response['choices'][0]['finish_reason'], reasoning_length=len(msg.get('reasoning_content') or ''),
                                  text_length=len(msg.get('content') or ''))), flush=True)
    (D / 'dialogue_history_replay.json').write_text(json.dumps(dict(responses=responses,native=records),ensure_ascii=False,indent=2)+'\n')


if __name__ == '__main__':
    asyncio.run(main())
