"""Native thought, cross-context scores, selected-prefix continuation and billing."""
import os
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from power_agent.bounded_repair_sampling_round72 import BoundedRepairLLM
from power_agent.public_repair_memory_round71 import PublicRepairMemory
from power_agent.action_prefill_reference_agent import ACTION_INPUT_PREFILL
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from scripts.shared_endpoint_actor_reservations import acquire,release
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser


async def main(api,output,grounded=False,q0_proposal=False,semantic=False,prefix_width=128):
    from dotenv import load_dotenv
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(key,None)
    path=Path(output);path.write_text(json.dumps(dict(phase='waiting_admission',pid=os.getpid(),model_calls=0,endpoint=api)))
    claim=None
    while claim is None:
        claim=acquire(api,1,path.stem,'native-ABI-probe')
        if claim is None:await asyncio.sleep(5)
    from power_agent.grounded_repair_sampling_round73 import GroundedRepairLLM,GroundedRepairMemory
    from power_agent.semantic_repair_sampling_round77 import SemanticRepairLLM,VerifiedRecoveryMemory
    llm_class=SemanticRepairLLM if semantic else GroundedRepairLLM if grounded else BoundedRepairLLM
    model=llm_class(model_name='Qwen/Qwen3.6-35B-A3B',api_base=api,
        tokenizer_path='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B',alpha=1.,proposal_temperature=1.,
        mcmc_steps=0,block_count=1,max_tokens=max(1024,prefix_width+512),request_timeout_sec=90.,
        direct_action_mode=True,action_prefill_mode=True,local_prefix_tokens=0,
        local_selection_seed=2026107200,bounded_thought_tokens=256,repair_mode='q0mh' if q0_proposal else 'mh')
    model.REPAIR_PREFIX_TOKENS=prefix_width
    model.configure_experience('',1.,1.);model.returned_budget=ReturnedTokenBudget(max(4096,2*prefix_width+2304))
    memory=(VerifiedRecoveryMemory(ROOT/'artifacts/verified_public_recovery_memory_round77_20261013.json')if semantic else
            GroundedRepairMemory(ROOT/'artifacts/grounded_full_recovery_memory_round73_20261013.json')
            if grounded else PublicRepairMemory(ROOT/'data/terminal_training_trajectories_20261005/reference_index.json'))
    feedback="FileNotFoundError: [Errno 2] No such file or directory: '/tmp/native_repair_probe/reports'"
    instruction='Fix the missing reports directory; create a Python program that emits50 sine and cosine values in a CSV with columns x,sin_x,cos_x and prints READY. Use a Python heredoc command; do not execute it yet in this ABI probe.'
    model.repair_cases=memory.retrieve(instruction,feedback);model.repair_feedback=feedback
    calls=[];metas=[]
    async def request(r):calls.append(json.loads(r.content))
    async def response(r):
        await r.aread();metas.append(r.json()['meta_info'])
    model._client.event_hooks['request']=[request];model._client.event_hooks['response']=[response]
    try:
        system=Path('/cpfs01/pnx/miniconda3/envs/tb2.1/lib/python3.12/site-packages/harbor/agents/terminus_2/templates/terminus-json-plain.txt').read_text().format(instruction=instruction,terminal_state=feedback)
        response=await model.continue_action_response(prompt='Return one JSON action that implements the requested repair and script; task_complete=false.',message_history=[dict(role='system',content=system)],prefix_token_ids=[],prefix_proposal_logprobs=[],prefix_base_logprobs=[],prefix_target_logprobs=[],max_new_tokens=512 if prefix_width==128 else prefix_width+512,sampling_temperature=1.,seed=2026107201)
        record=model.local_records[0];thought=model.thought_records[0]
        selected=record['proposal_ids']if record['accepted']else record['primary_ids']
        suffix=thought['native_ids']+thought['closing_input_ids']+model.base_tokenizer.encode(ACTION_INPUT_PREFILL,add_special_tokens=False).ids
        q0=calls[1]['input_ids'];qe=calls[2]['input_ids']
        parsed=TerminusJSONPlainParser().parse_response(response.content)
        tail=next((c for c in calls[3 if q0_proposal else 5:]if c['sampling_params']['max_new_tokens']>0),None)
        checks=dict(frozen_native_thought_same_in_q0_and_qe=q0[-len(suffix):]==qe[-len(suffix):]==suffix,
            configured_prefix_width=record['width']==prefix_width and all(c['sampling_params']['max_new_tokens']==prefix_width for c in calls[1:3]),
            same_thought_emitted_once=calls[0]['sampling_params']['max_new_tokens']<=256,
            correct_proposal_context=(q0==qe) if q0_proposal else(q0!=qe),
            selected_prefix_continued_once_under_q0=tail['input_ids']==q0+selected if tail else response.completion_token_ids==selected,
            correct_acceptance_ratio=abs(record['log_accept']-min(0.,record['proposal_log_p0']-record['primary_log_p0']+2*(record['proposal_B']-record['primary_B'])-record['proposal_log_qe']+record['primary_log_qe']))<1e-9,
            all_physical_generation_charged=sum(m['completion_tokens']for m in metas)==model.returned_budget.used==response.usage.completion_tokens,
            all_input_calls_in_returned_usage=sum(m['prompt_tokens']for m in metas)==response.usage.prompt_tokens,
            action_ID_alignment=len(response.completion_token_ids)==len(response.logprobs)==len(response.extra['target_logprobs']),
            valid_action=not parsed.error and bool(parsed.commands))
        if q0_proposal:
            checks.update(q0_density_cancels=abs(record['log_accept']-min(0.,2*(record['proposal_B']-record['primary_B'])))<1e-9)
            if semantic:
                checks.update(two_semantic_zero_output_scores=record['score_requests']==2 and sum(c['sampling_params']['max_new_tokens']==0 for c in calls)==2,
                    semantic_scores_on_actual_candidate_ids=[r['candidate_ids']for r in model.semantic_score_records]==[record['primary_ids'],record['proposal_ids']],
                    binary_label_scores_requested=all(len(c['token_ids_logprob'])==2 for c in calls if c['sampling_params']['max_new_tokens']==0))
            else:
                checks.update(no_extra_score_requests=record['score_requests']==0 and all(c['sampling_params']['max_new_tokens']>0 for c in calls))
        else:
            checks.update(score_qe_on_actual_primary_IDs=calls[3]['input_ids']==qe+record['primary_ids'],
                score_q0_on_actual_proposal_IDs=calls[4]['input_ids']==q0+record['proposal_ids'],
                two_zero_output_scores=calls[3]['sampling_params']['max_new_tokens']==calls[4]['sampling_params']['max_new_tokens']==0)
        proof=dict(phase='terminal',passed=all(checks.values()),checks=checks,endpoint=api,pid=os.getpid(),model_calls=len(calls),physical_output=model.returned_budget.used,retained_action_tokens=len(response.completion_token_ids),thought=thought,MH=record,actual_action=response.content,public_case_count=len(model.repair_cases),VM_calls=0,Fable_calls=0,scope='Actual native generation/scoring/accounting, not task-success or exact-target-sample claim.')
        path.write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
    except Exception as error:
        path.write_text(json.dumps(dict(phase='terminal',passed=False,endpoint=api,error=type(error).__name__+': '+str(error),model_calls=len(calls),known_output=sum(m.get('completion_tokens',0)for m in metas)),indent=2)+'\n');raise
    finally:
        await model._client.aclose();release(claim['token'],'bounded_repair_native_probe_terminal')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--api',required=True);parser.add_argument('--output',required=True);parser.add_argument('--grounded',action='store_true');parser.add_argument('--q0-proposal',action='store_true');parser.add_argument('--semantic',action='store_true');parser.add_argument('--prefix-width',type=int,default=128);args=parser.parse_args();asyncio.run(main(args.api,args.output,args.grounded,args.q0_proposal,args.semantic,args.prefix_width))
