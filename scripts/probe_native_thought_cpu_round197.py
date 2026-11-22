"""Offline native Agent/LLM/HTTP qualification for native-thinking profiles."""
import asyncio
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import httpx
from dotenv import load_dotenv

os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from power_agent.native_thought_recipe_round197 import NativeThoughtRecipeAgent, native_thought_profiles
from scripts.audit_native_thought_recipe_round197 import audit_native_thought_reply

DEST=ROOT/'artifacts/native_thought_recipe_round197_20261017'


async def main():
    DEST.mkdir(exist_ok=True)
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    manifest=json.loads((ROOT/'artifacts/tb21_manifest_qwen35_two_endpoint_sampling_round162_20261016.json').read_text())
    row=next(r for r in manifest['rows']if r['arm']=='native_stats')
    config=json.loads(Path(row['configuration']).read_text())
    records=[]
    with patch('httpx.AsyncHTTPTransport.handle_async_request',side_effect=AssertionError('Offline real HTTP blocked')), \
         patch('httpx.HTTPTransport.handle_request',side_effect=AssertionError('Offline real HTTP blocked')):
        for arm in ['native_thought_precise_action','split_native_control']:
            kwargs=dict(config['agent']['kwargs']);kwargs['experiment_arm']=arm
            agent=NativeThoughtRecipeAgent(model_name=config['agent']['model_name'],logs_dir=DEST,**kwargs)
            model=agent._llm
            thought=model.tokenizer.encode('Ready.',add_special_tokens=False).ids+[248069]
            action=model.tokenizer.encode('{"analysis":"ready","plan":"finish","commands":[],"task_complete":true}',add_special_tokens=False).ids+[248046]
            excluded=set(thought+action)
            others=[i for i in range(140000,141000)if i not in excluded][:64]
            pieces=iter([thought,action]);wire=[]
            async def mock(request):
                payload=json.loads(request.content);ids=next(pieces)
                native=payload['sampling_params']['top_k']==-1
                raw=[[math.log(.001 if native else .6),i,None]for i in ids]
                tops=([[[math.log(.95/64),j,None]for j in others]for i in ids]if native else
                    [[[math.log(.6),i,None],[math.log(.36),others[0],None],[math.log(.04),others[1],None]]for i in ids])
                data=dict(meta_info=dict(prompt_tokens=len(payload['input_ids']),completion_tokens=len(ids),
                    cached_tokens=0,finish_reason=dict(type='stop'),output_token_logprobs=raw,
                    output_top_logprobs=tops))
                wire.append(dict(payload=payload,response=data))
                return httpx.Response(200,json=data)
            await model._client.aclose()
            async with httpx.AsyncClient(trust_env=False,transport=httpx.MockTransport(mock))as client:
                model._client=client
                response=await model.continue_action_response(prompt='Return exactly the requested JSON, without commands.',
                    message_history=[],prefix_token_ids=[],prefix_base_logprobs=[],prefix_proposal_logprobs=[],
                    max_new_tokens=80000,sampling_temperature=.6,seed=2026106101)
            dual=response.extra['dual_logprobs']
            published=dict(completion_token_ids=response.completion_token_ids,base_logprobs=dual['base_logprobs'],
                           proposal_logprobs=dual['proposal_logprobs'])
            audit=audit_native_thought_reply(wire,published,action_code=arm=='native_thought_precise_action')
            assert audit['consistent']and response.completion_token_ids==thought+action
            assert response.extra['generation_status']=='complete'and json.loads(response.content)['task_complete']is True
            assert dual['proposal_temperature']is None and model.returned_budget.used==len(thought)+len(action)
            assert wire[1]['payload']['input_ids']==wire[0]['payload']['input_ids']+thought
            records.append(dict(arm=arm,constructor_passed=True,reply_cap=model.max_tokens,
                native_response_assembly_passed=True,all_HTTP_requests_mocked=True,mock_requests=len(wire),
                mock_returned_tokens=len(response.completion_token_ids),charged_tokens=model.returned_budget.used,
                profiles=native_thought_profiles(arm=='native_thought_precise_action'),stages=model.phase_records,audit=audit))
    result=dict(at=datetime.now(timezone.utc).isoformat(),complete=True,records=records,
        actual_network_calls=0,actual_model_calls=0,formal_task_calls=0,environment_calls=0,task_gain_proven=False,
        scope='Actual constructors/native response assembly and serializedHTTP via MockTransport; realHTTP explicitly blocked. No true service or task efficacy qualification.')
    (DEST/'cpu_integration.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k!='records'}))


if __name__=='__main__':asyncio.run(main())
