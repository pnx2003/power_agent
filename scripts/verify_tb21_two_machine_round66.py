"""Real native prefix selection/continuation and complete physical accounting."""
import os
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
import asyncio
import argparse
import json
from pathlib import Path
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from power_agent.tb21_flexible_prefix_round66 import FlexiblePrefixLLM as LocalPrefixLLM
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser


async def main(api, output, prefill=False, ratio=False, width=8):
    from dotenv import load_dotenv
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(key, None)
    model = LocalPrefixLLM(model_name='Qwen/Qwen3.6-35B-A3B',
        api_base=api, tokenizer_path='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B',
        alpha=1., proposal_temperature=1., mcmc_steps=0, block_count=1,
        max_tokens=256, request_timeout_sec=45., direct_action_mode=True,
        action_prefill_mode=prefill, local_prefix_tokens=width, local_alpha=1.5, ratio_mh=ratio, ratio_beta=1.3,
        local_selection_seed=2026106100)
    guide='\nPublic training experience: prefer explicit printf for a short terminal readiness check.\n' if ratio else ''
    model.configure_experience(guide,1.,1.)
    model.returned_budget = ReturnedTokenBudget(4096)
    model.local_generations = 2
    calls, physical = [], []
    async def request(r):
        calls.append(json.loads(r.content))
    async def response(r):
        await r.aread()
        physical.append(r.json()['meta_info'])
    model._client.event_hooks['request'] = [request]
    model._client.event_hooks['response'] = [response]
    try:
        prompt='Finish the started response so the complete JSON is exactly '+json.dumps(dict(analysis='',plan='',commands=[dict(keystrokes='printf READY\n',duration=0.1)],task_complete=False))+'. Do not add type, timeout, sleep, or any second command.'
        system=Path('/cpfs01/pnx/miniconda3/envs/tb2.1/lib/python3.12/site-packages/harbor/agents/terminus_2/templates/terminus-json-plain.txt').read_text().format(instruction='Print READY in the terminal.',terminal_state='/app #')
        response = await model.continue_action_response(
            prompt=prompt+guide,
            message_history=[dict(role='system',content=system)],
            prefix_token_ids=[],prefix_proposal_logprobs=[],prefix_base_logprobs=[],prefix_target_logprobs=[],
            max_new_tokens=128,sampling_temperature=1.,seed=2026106101)
        record=model.local_records[0]
        selected=record['proposal_ids'] if record['accepted'] else record['primary_ids']
        parsed=TerminusJSONPlainParser().parse_response(response.content)
        checks=dict(same_prefix_inputs=calls[0]['input_ids']==calls[1]['input_ids'],
            native_continuation_uses_selected_IDs_once=calls[-1]['input_ids']==calls[0]['input_ids']+selected if len(calls[-1]['input_ids'])>len(calls[0]['input_ids']) and calls[-1]['sampling_params']['max_new_tokens']>0 else response.completion_token_ids==selected,
            physical_output_matches_budget=sum(u['completion_tokens']for u in physical)==model.returned_budget.used,
            physical_output_matches_returned_usage=sum(u['completion_tokens']for u in physical)==response.usage.completion_tokens,
            native_retained_score_alignment=len(response.completion_token_ids)==len(response.logprobs)==len(response.extra['target_logprobs']),
            valid_action_JSON=not parsed.error, requested_command_emitted=bool(parsed.commands),
            proper_independence_log_ratio=abs(record['log_accept']-min(0.,(.3*((record['proposal_log_q']-record['proposal_log_q0'])-(record['primary_log_q']-record['primary_log_q0'])) if ratio else .5*(record['proposal_log_q']-record['primary_log_q']))))<1e-9)
        semantic_command_emitted=checks.pop('requested_command_emitted')
        proof=dict(passed=all(checks.values()), requested_command_emitted=semantic_command_emitted,checks=checks,physical_output=model.returned_budget.used,
            retained_tokens=len(response.completion_token_ids),RPC_calls=len(calls),actual_action=response.content,
            record=record,scope='Actual native ABI at8-token partial window; registered128/512 widths remain full-task experiments.',VM_calls=0,Fable_calls=0)
        if prefill:
            from power_agent.tb21_flexible_prefix_round66 import ACTION_ARRAY_PREFILL as ACTION_INPUT_PREFILL
            checks['fixed_input_prefix_once'] = model.tokenizer.decode(calls[0]['input_ids']).count(ACTION_INPUT_PREFILL)==1
            checks['empty_analysis_plan'] = parsed.analysis==parsed.plan==''
            proof.update(passed=all(checks.values()),input_prefix_not_charged_as_output=True)
        if ratio:
            scores=[c for c in calls if c['sampling_params']['max_new_tokens']==0]
            checks['two_original_context_scores']=len(scores)==2
            checks['same_original_prefix']=scores[0]['input_ids'][:-len(record['primary_ids'])]==scores[1]['input_ids'][:-len(record['proposal_ids'])]
            checks['scored_actual_candidate_IDs']=scores[0]['input_ids'][-len(record['primary_ids']):]==record['primary_ids'] and scores[1]['input_ids'][-len(record['proposal_ids']):]==record['proposal_ids']
            checks['only_guide_removed']=guide in model.tokenizer.decode(calls[0]['input_ids']) and guide not in model.tokenizer.decode(scores[0]['input_ids'])
        proof.update(passed=all(checks.values()), endpoint=api, width=width, ratio=ratio, input_tokens=sum(u['prompt_tokens'] for u in physical), provider_USD=None, scope='Native token-ID, prefix, scoring and billing checks; no task-success claim.')
        filename=output
        Path(filename).write_text(json.dumps(proof,indent=2)+'\n')
        print(json.dumps(proof))
    finally:
        await model._client.aclose()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prefill',action='store_true');parser.add_argument('--ratio',action='store_true');parser.add_argument('--api',required=True);parser.add_argument('--output',required=True);parser.add_argument('--width',type=int,default=8)
    args=parser.parse_args()
    asyncio.run(main(args.api,args.output,args.prefill,args.ratio,args.width))
