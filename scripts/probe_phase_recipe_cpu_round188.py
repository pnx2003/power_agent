"""Exercise actual Agent/LLM constructors and native response assembly offline."""
import asyncio
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

from dotenv import load_dotenv

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from power_agent.phase_recipe_round188 import PhaseRecipeAgent
from scripts.audit_phase_recipe_round188 import audit_phase_reply

DEST=ROOT/'artifacts/phase_recipe_round188_20261016'


async def main():
    DEST.mkdir(exist_ok=True)
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    manifest=json.loads((ROOT/'artifacts/tb21_manifest_qwen35_two_endpoint_sampling_round162_20261016.json').read_text())
    row=next(r for r in manifest['rows']if r['arm']=='code_recipe')
    config=json.loads(Path(row['configuration']).read_text())
    records=[]
    with patch('httpx.AsyncClient.send',side_effect=AssertionError('Offline probe attempted HTTP transport')), \
         patch('httpx.Client.send',side_effect=AssertionError('Offline probe attempted HTTP transport')):
        for arm in ['phase_recipe','split_general_control']:
            kwargs=dict(config['agent']['kwargs']);kwargs['experiment_arm']=arm
            agent=PhaseRecipeAgent(model_name=config['agent']['model_name'],logs_dir=DEST,**kwargs)
            model=agent._llm
            thought=model.base_tokenizer.encode('Check the environment.',add_special_tokens=False).ids+[model.phase_think_end_id]
            content='{"analysis":"ready","plan":"finish","commands":[],"task_complete":true}'
            action=model.base_tokenizer.encode(content,add_special_tokens=False).ids+[248046]
            pieces=iter([thought,action]);requests=[];wire=[]
            async def generate(payload):
                requests.append(payload)
                ids=next(pieces)
                result=dict(meta_info=dict(prompt_tokens=len(payload['input_ids']),completion_tokens=len(ids),cached_tokens=0,
                    output_token_logprobs=[[math.log(.6),i,None]for i in ids],
                    output_top_logprobs=[[[math.log(.6),i,None],[math.log(.36),(i+1001)%200000,None],
                                         [math.log(.04),(i+2003)%200000,None]]for i in ids],
                    finish_reason=dict(type='stop')))
                wire.append(dict(payload=payload,response=result))
                return result
            model._post_generate=generate
            before=model.returned_budget.used
            response=await model.continue_action_response(prompt='Emit a valid JSON response without commands.',
                message_history=[],prefix_token_ids=[],prefix_proposal_logprobs=[],prefix_base_logprobs=[],
                max_new_tokens=80000,sampling_temperature=.6,seed=2026106101)
            assert response.completion_token_ids==thought+action
            assert response.extra['generation_status']=='complete'
            assert json.loads(response.content)['task_complete']is True
            assert response.extra['dual_logprobs']['proposal_temperature']is None
            assert len(response.logprobs)==len(thought)+len(action)
            assert model.returned_budget.used-before==len(response.completion_token_ids)
            assert requests[1]['input_ids']==requests[0]['input_ids']+thought
            assert requests[1]['sampling_params']['max_new_tokens']==80000-len(thought)
            assert model.phase_existing_reply_ids==[]
            dual=response.extra['dual_logprobs']
            audit=audit_phase_reply(wire,dict(completion_token_ids=response.completion_token_ids,
                base_logprobs=dual['base_logprobs'],proposal_logprobs=dual['proposal_logprobs']),
                action_code=arm=='phase_recipe',role_stops=model.stop_token_ids)
            assert audit['consistent'],audit
            records.append(dict(arm=arm,constructor_passed=True,actual_native_response_assembly_passed=True,
                reply_cap=model.max_tokens,natural_boundary_id=model.phase_think_end_id,
                fake_returned_tokens=len(response.completion_token_ids),charged_tokens=model.returned_budget.used-before,
                stages=model.phase_records,synthetic_requests=len(requests),actual_network_calls=0,
                synthetic_wire_audit=audit))
    result=dict(at=datetime.now(timezone.utc).isoformat(),complete=True,records=records,
        actual_model_calls=0,environment_calls=0,formal_task_calls=0,task_gain_proven=False,
        scope='Actual constructors/tokenizer/native LLM response assembly with synthetic per-stage model responses and HTTP sends blocked. Not a real model transport or task efficacy test.')
    (DEST/'cpu_integration.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(complete=True,arms=[r['arm']for r in records],actual_model_calls=0)))


if __name__=='__main__':asyncio.run(main())
