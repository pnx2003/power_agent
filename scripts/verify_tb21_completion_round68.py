"""Real native action-MH followed by an ordinary empty-command confirmation."""
import os
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from power_agent.tb21_completion_aware_round68 import CompletionAwareLLM
from power_agent.action_prefill_reference_agent import ACTION_INPUT_PREFILL
from power_agent.direct_action_reference_agent import CLOSED_HEADER
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from scripts.shared_endpoint_actor_reservations import acquire,release
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser


async def main(api,output):
    from dotenv import load_dotenv
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(key,None)
    proof=Path(output)
    proof.write_text(json.dumps(dict(phase='waiting_admission',pid=os.getpid(),endpoint=api,model_calls=0)))
    claim=None
    while claim is None:
        claim=acquire(api,1,proof.stem,'native-ABI-probe')
        if claim is None:await asyncio.sleep(5)
    model=CompletionAwareLLM(model_name='Qwen/Qwen3.6-35B-A3B',api_base=api,
        tokenizer_path='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B',alpha=1.,proposal_temperature=1.,
        mcmc_steps=0,block_count=1,max_tokens=256,request_timeout_sec=45.,
        direct_action_mode=True,action_prefill_mode=True,local_prefix_tokens=8,
        local_alpha=1.3,ratio_mh=True,ratio_beta=1.3,local_selection_seed=2026106800)
    guide='\nPublic training experience: use printf for a short readiness check.\n'
    model.configure_experience(guide,1.,1.);model.returned_budget=ReturnedTokenBudget(4096)
    model.local_generations=2;calls=[];usages=[]
    async def request(r):calls.append(json.loads(r.content))
    async def response(r):
        await r.aread();usages.append(r.json()['meta_info'])
    model._client.event_hooks['request']=[request];model._client.event_hooks['response']=[response]
    try:
        system=Path('/cpfs01/pnx/miniconda3/envs/tb2.1/lib/python3.12/site-packages/harbor/agents/terminus_2/templates/terminus-json-plain.txt').read_text().format(instruction='Print READY in the terminal.',terminal_state='/app #')
        action_prompt='Finish the already-started response as '+json.dumps(dict(analysis='',plan='',commands=[dict(keystrokes='printf READY\n',duration=.1)],task_complete=False))+guide
        base=dict(prefix_token_ids=[],prefix_proposal_logprobs=[],prefix_base_logprobs=[],prefix_target_logprobs=[],max_new_tokens=128,sampling_temperature=1.)
        normal=await model.continue_action_response(prompt=action_prompt,message_history=[dict(role='system',content=system)],seed=2026106801,**base)
        record=model.local_records[0];selected=record['proposal_ids']if record['accepted']else record['primary_ids']
        normal_calls=len(calls);counter=model.local_generations
        model.completion_confirmation_mode=True
        confirmation_prompt='Previous public task_complete=true; terminal output is READY. Confirm that the task is complete with exactly '+json.dumps(dict(analysis='',plan='',commands=[],task_complete=True))+guide
        confirmation=await model.continue_action_response(prompt=confirmation_prompt,message_history=[dict(role='system',content=system),dict(role='assistant',content=normal.content)],seed=2026106802,**base)
        parsed=TerminusJSONPlainParser().parse_response(confirmation.content)
        before=TerminusJSONPlainParser().parse_response(normal.content)
        checks=dict(normal_same_candidate_inputs=calls[0]['input_ids']==calls[1]['input_ids'],
            normal_prefill_once=model.tokenizer.decode(calls[0]['input_ids']).count(ACTION_INPUT_PREFILL)==1,
            normal_valid_command=not before.error and bool(before.commands),
            normal_selected_prefix_continued_once=calls[normal_calls-1]['input_ids']==calls[0]['input_ids']+selected,
            confirmation_closed_header_only=model.tokenizer.decode(calls[-1]['input_ids'],skip_special_tokens=False).endswith(CLOSED_HEADER),
            confirmation_one_RPC_no_MH=len(calls)==normal_calls+1 and len(model.local_records)==1,
            confirmation_does_not_advance_action_counter=model.local_generations==counter,
            confirmation_valid_empty_complete=not parsed.error and not parsed.commands and parsed.is_task_complete,
            physical_generation_charge_exact=sum(u['completion_tokens']for u in usages)==model.returned_budget.used==normal.usage.completion_tokens+confirmation.usage.completion_tokens,
            ratio_two_zero_output_scores=sum(c['sampling_params']['max_new_tokens']==0 for c in calls)==2)
        result=dict(phase='terminal',pid=os.getpid(),endpoint=api,passed=all(checks.values()),checks=checks,normal_action=normal.content,confirmation=confirmation.content,confirmation_input_tail=model.tokenizer.decode(calls[-1]['input_ids'][-32:],skip_special_tokens=False),model_calls=len(calls),physical_output=model.returned_budget.used,input_tokens=sum(u['prompt_tokens']for u in usages),MH=record,Fable_calls=0,scope='Native mode switch and scoring ABI; actual harness state binding is separately checked in full tasks.')
        proof.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
    except Exception as error:
        proof.write_text(json.dumps(dict(phase='terminal',passed=False,error=type(error).__name__+': '+str(error),model_calls=len(calls),endpoint=api),indent=2)+'\n');raise
    finally:
        await model._client.aclose();release(claim['token'],'native_completion_probe_terminal')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--api',required=True);parser.add_argument('--output',required=True);args=parser.parse_args();asyncio.run(main(args.api,args.output))
