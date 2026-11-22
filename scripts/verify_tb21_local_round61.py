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
from power_agent.tb21_local_sampling_round61 import LocalPrefixLLM, prefix_log_accept
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser


async def main(prefill=False):
    from dotenv import load_dotenv
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(key, None)
    model = LocalPrefixLLM(model_name='Qwen/Qwen3.6-35B-A3B',
        api_base='http://109.22.128.152:18600/v1', tokenizer_path='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B',
        alpha=1., proposal_temperature=1., mcmc_steps=0, block_count=1,
        max_tokens=256, request_timeout_sec=45., direct_action_mode=True,
        action_prefill_mode=prefill, local_prefix_tokens=8, local_alpha=1.5,
        local_selection_seed=2026106100)
    model.configure_experience('',1.,1.)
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
        prompt = ('Complete the already started command string with printf READY followed by a newline, '
                  'then duration0.1, close commands array and set task_complete=false. No new analysis/plan fields.'
                  if prefill else 'Return exactly {"analysis":"","plan":"","commands":[{"keystrokes":"printf READY\\n","duration":0.1}],"task_complete":false}.')
        response = await model.continue_action_response(
            prompt=prompt,
            message_history=[dict(role='system',content='You are a terminal agent. Return one complete JSON object, no markdown.')],
            prefix_token_ids=[],prefix_proposal_logprobs=[],prefix_base_logprobs=[],prefix_target_logprobs=[],
            max_new_tokens=128,sampling_temperature=1.,seed=2026106101)
        record=model.local_records[0]
        selected=record['proposal_ids'] if record['accepted'] else record['primary_ids']
        parsed=TerminusJSONPlainParser().parse_response(response.content)
        checks=dict(same_prefix_inputs=calls[0]['input_ids']==calls[1]['input_ids'],
            native_continuation_uses_selected_IDs_once=calls[2]['input_ids']==calls[0]['input_ids']+selected,
            physical_output_matches_budget=sum(u['completion_tokens']for u in physical)==model.returned_budget.used,
            physical_output_matches_returned_usage=sum(u['completion_tokens']for u in physical)==response.usage.completion_tokens,
            native_retained_score_alignment=len(response.completion_token_ids)==len(response.logprobs)==len(response.extra['target_logprobs']),
            parsed_commands=bool(parsed.commands),
            proper_independence_log_ratio=abs(record['log_accept']-min(0.,.5*(record['proposal_log_q']-record['primary_log_q'])))<1e-9)
        proof=dict(passed=all(checks.values()),checks=checks,physical_output=model.returned_budget.used,
            retained_tokens=len(response.completion_token_ids),RPC_calls=len(calls),actual_action=response.content,
            record=record,scope='Actual native ABI at8-token partial window; registered128/512 widths remain full-task experiments.',VM_calls=0,Fable_calls=0)
        if prefill:
            from power_agent.action_prefill_reference_agent import ACTION_INPUT_PREFILL
            checks['fixed_input_prefix_once'] = model.tokenizer.decode(calls[0]['input_ids']).count(ACTION_INPUT_PREFILL)==1
            checks['empty_analysis_plan'] = parsed.analysis==parsed.plan==''
            proof.update(passed=all(checks.values()),input_prefix_not_charged_as_output=True)
        filename='tb21_command_prefix_native_proof_round62_20261013.json' if prefill else 'tb21_local_native_proof_round61_20261013.json'
        (ROOT/'artifacts'/filename).write_text(json.dumps(proof,indent=2)+'\n')
        print(json.dumps(proof))
    finally:
        await model._client.aclose()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prefill',action='store_true')
    asyncio.run(main(parser.parse_args().prefill))
