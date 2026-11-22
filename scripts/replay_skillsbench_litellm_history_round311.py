"""Compare old and corrected translation on a real task with captured tools."""
import asyncio
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import httpx

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts import skillsbench_official_gateway_round310 as gateway
from power_agent.responses_compat_round310 import chat_request

D = ROOT / 'artifacts/skillsbench_adapter_audit_round311_20261019'
SWEEP = ROOT / 'artifacts/skillsbench_official_round310_20261019'
gateway.core.DEST = D
parser=argparse.ArgumentParser()
parser.add_argument('--arm',choices=['base','thought05'],default='base')
parser.add_argument('--modes',nargs='+',choices=['original','merged','restored_reasoning'],default=['original','merged','restored_reasoning'])
args=parser.parse_args()


async def main():
    spec = importlib.util.spec_from_file_location('original_responses_adapter', SWEEP/'source/responses_compat_round310.py')
    original_adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original_adapter)
    native_request = json.loads(next((D/'transport/base-3').glob('*.request.json')).read_text())['body']
    artifacts = SWEEP/'trials/thought05/dialogue-parser/attempt1/artifacts'
    atif = json.loads(next(artifacts.rglob('atif.json')).read_text())
    trajectory = [json.loads(s) for s in next(artifacts.rglob('acp_trajectory.jsonl')).read_text().splitlines()]
    user = next(s['message'] for s in atif['steps'] if s['source'] == 'user')
    agent = next(s for s in atif['steps'] if s['source'] == 'agent')
    result = next(s for s in trajectory if s['type'] == 'tool_call')
    output = '\n'.join(c['content'].get('text', '') for c in result['content'] if c['type'] == 'content')
    tool_call = dict(type='function_call',call_id='read_script',name='Read',arguments='{"file_path":"/app/script.txt"}')
    text = dict(type='message',role='assistant',content=[dict(type='output_text',text=agent['reasoning_content']),dict(type='output_text',text=agent['message'])])
    request = dict(model=gateway.core.MODEL, instructions=native_request['instructions'], tools=native_request['tools'],
                   max_output_tokens=6000, input=[dict(role='user',content=user),tool_call,text,
                   dict(type='function_call_output',call_id='read_script',output=output)])
    records=[]
    original_physical = gateway.core.physical

    async def capture(client,path,payload,audit):
        payload['sampling_params']['sampling_seed']=42
        data=await original_physical(client,path,payload,audit)
        records.append(dict(mode=audit['reply_id'],text=data.get('text'),finish_reason=data['meta_info'].get('finish_reason')))
        return data

    gateway.core.physical=capture
    results=[]
    async with httpx.AsyncClient(trust_env=False,timeout=120) as client:
        for mode in args.modes:
            body=(original_adapter.chat_request if mode=='original' else chat_request)(request)
            if mode=='restored_reasoning':
                body=chat_request(request,assistant_history={'read_script':dict(content=agent['message'],reasoning_content=agent['reasoning_content'])})
            response=await gateway.core.manager(client,body,args.arm,dict(arm=args.arm,role='main',scenario='litellm-history-replay',reply_id=mode))
            msg=response['choices'][0]['message']
            summary=dict(arm=args.arm,mode=mode,tool_calls=len(msg.get('tool_calls') or []),finish=response['choices'][0]['finish_reason'],
                         natural_thought_close=any('</think>' in r['text'] for r in records if r['mode']==mode),reasoning_length=len(msg.get('reasoning_content') or ''),
                         text_length=len(msg.get('content') or ''),history_roles=[m['role'] for m in body['messages']])
            results.append(dict(summary=summary,response=response));print(json.dumps(summary),flush=True)
            (D/f'litellm_history_replay_verified_{args.arm}.json').write_text(json.dumps(dict(results=results,native=records),ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    asyncio.run(main())
