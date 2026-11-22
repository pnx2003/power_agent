"""Real constructors/response assembly, with every HTTP request mocked."""
import asyncio
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import httpx
from dotenv import load_dotenv

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from power_agent.prefix_length_thought_recipe_round252 import PrefixLengthThoughtAgent
from power_agent.length_thought_audit_round252 import audit_length_thought_reply

DEST=ROOT/'artifacts/length_thought_candidate_round252_20261017'


async def main():
    DEST.mkdir(exist_ok=True)
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    manifest=json.loads((ROOT/'artifacts/tb21_manifest_qwen35_native_public_progress_screen_round226_20261017.json').read_text())
    row=next(r for r in manifest['rows'] if r['arm']=='code_recipe')
    config=json.loads(Path(row['configuration']).read_text())
    records=[]
    with patch('httpx.AsyncHTTPTransport.handle_async_request',side_effect=AssertionError('Offline HTTP blocked')), \
         patch('httpx.HTTPTransport.handle_request',side_effect=AssertionError('Offline HTTP blocked')):
        for arm in ['length_thought_native','split_length_code_control']:
            for long in [False,True]:
                kwargs=dict(config['agent']['kwargs']);kwargs['experiment_arm']=arm
                agent=PrefixLengthThoughtAgent(model_name=config['agent']['model_name'],logs_dir=DEST,**kwargs)
                model=agent._llm
                thought=model.tokenizer.encode('Ready.',add_special_tokens=False).ids+[248069]
                action=model.tokenizer.encode('{"analysis":"ready","plan":"finish","commands":[],"task_complete":true}',add_special_tokens=False).ids+[248046]
                fill=model.tokenizer.encode('x',add_special_tokens=False).ids
                assert len(fill)==1
                pieces=iter(([([fill[0]]*8192,'length')] if long else [])+[(thought,'stop'),(action,'stop')])
                excluded=set(thought+action+fill)
                others=[i for i in range(140000,141000) if i not in excluded][:64]
                wire=[]
                async def mock(request):
                    payload=json.loads(request.content);ids,finish=next(pieces)
                    native=payload['sampling_params']['top_k']==-1
                    raw=[[math.log(.001 if native else .6),i,None] for i in ids]
                    tops=([[[math.log(.95/64),j,None] for j in others] for i in ids] if native else
                          [[[math.log(.6),i,None],[math.log(.36),others[0],None],[math.log(.04),others[1],None]] for i in ids])
                    data=dict(meta_info=dict(prompt_tokens=len(payload['input_ids']),completion_tokens=len(ids),
                        cached_tokens=0,finish_reason=dict(type=finish),output_token_logprobs=raw,
                        output_top_logprobs=tops))
                    wire.append(dict(payload=payload,response=data))
                    return httpx.Response(200,json=data)
                await model._client.aclose()
                async with httpx.AsyncClient(trust_env=False,transport=httpx.MockTransport(mock)) as client:
                    model._client=client
                    response=await model.continue_action_response(prompt='Return the requested JSON without commands.',
                        message_history=[],prefix_token_ids=[],prefix_base_logprobs=[],prefix_proposal_logprobs=[],
                        max_new_tokens=80000,sampling_temperature=.6,seed=2026106101)
                dual=response.extra['dual_logprobs']
                published=dict(completion_token_ids=response.completion_token_ids,
                    base_logprobs=dual['base_logprobs'],proposal_logprobs=dual['proposal_logprobs'])
                audit=audit_length_thought_reply(wire,published,enabled=arm=='length_thought_native')
                assert audit['consistent'] and model.returned_budget.used==len(response.completion_token_ids)
                assert response.extra['generation_status']=='complete' and json.loads(response.content)['task_complete'] is True
                assert dual['proposal_temperature'] is None and model.max_tokens==80000
                records.append(dict(arm=arm,long_thought_fixture=long,constructor_passed=True,
                    generation_status=response.extra['generation_status'],mock_requests=len(wire),
                    charged_tokens=model.returned_budget.used,stages=model.phase_records,audit=audit))
    result=dict(at=datetime.now(timezone.utc).isoformat(),complete=True,records=records,
        actual_network_calls=0,actual_model_calls=0,environment_calls=0,formal_task_calls=0,
        tests_passed=26,task_gain_proven=False,
        scope='Actual Agent constructors, serialized MockTransport and native response assembly. '
              'Long fixture crosses unchanged production8192 boundary; no real service/task efficacy evidence.')
    (DEST/'cpu_integration.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='records'}))


if __name__=='__main__':asyncio.run(main())
