"""Two real native suffix requests verify continuation and physical billing."""
import os
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from dotenv import load_dotenv
from power_agent.action_prefill_reference_agent import ActionPrefillLLM, ACTION_INPUT_PREFILL
from power_agent.direct_action_reference_agent import CLOSED_HEADER
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from scripts.shared_endpoint_actor_reservations import acquire, release

ROOT=Path('/cpfs01/pnx/power_agent')


async def main():
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']:
        os.environ.pop(key,None)
    api='http://109.22.128.152:18600/v1';claim=None
    while claim is None:
        claim=acquire(api,1,'action-prefill-native-continuation-round56','native-ABI-probe')
        if claim is None:await asyncio.sleep(5)
    actor=ActionPrefillLLM(model_name='Qwen/Qwen3.6-35B-A3B',api_base=api,
        tokenizer_path='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B',alpha=1.,proposal_temperature=1.,
        mcmc_steps=0,block_count=1,max_tokens=256,request_timeout_sec=40.)
    actor.configure_experience('',1.,1.);actor.returned_budget=ReturnedTokenBudget(256)
    calls=[];usages=[]
    async def request(r):calls.append(json.loads(r.content))
    async def response(r):
        await r.aread();data=r.json();usages.append(data.get('meta_info')or data.get('usage')or{})
    actor._client.event_hooks['request']=[request];actor._client.event_hooks['response']=[response]
    prompt='Complete the already-started action JSON with exactly one command object: keystrokes="printf PREFILL_READY\\n", duration=0.1; then task_complete=false. No additional analysis or plan keys.'
    history=[dict(role='system',content='You are a terminal agent. Complete the assistant JSON prefix. Commands have keystrokes and duration fields. No markdown.')]
    started=time.monotonic()
    try:
        first=await actor.continue_action_response(prompt=prompt,message_history=history,
            prefix_token_ids=[],prefix_proposal_logprobs=[],prefix_base_logprobs=[],prefix_target_logprobs=[],
            max_new_tokens=8,sampling_temperature=1.,seed=2026105611)
        assert first.extra['generation_status']=='length'
        ids=first.completion_token_ids;dual=first.extra['dual_logprobs']
        final=await actor.continue_action_response(prompt=prompt,message_history=history,
            prefix_token_ids=ids,prefix_proposal_logprobs=dual['proposal_logprobs'],
            prefix_base_logprobs=dual['base_logprobs'],prefix_target_logprobs=first.extra['target_logprobs'],
            max_new_tokens=128,sampling_temperature=1.,seed=2026105612)
        diagnostic=dict(first_status=first.extra['generation_status'],final_status=final.extra['generation_status'],
            first_physical_suffix=actor.tokenizer.decode(first.completion_token_ids,skip_special_tokens=False),
            final_physical_suffix=actor.tokenizer.decode(final.completion_token_ids,skip_special_tokens=False),
            first_input=actor.tokenizer.decode(calls[0]['input_ids'],skip_special_tokens=False),
            physical_usage=usages,charge=actor.returned_budget.used)
        (ROOT/'artifacts/action_prefill_ABI_diagnostic_round56b_20261013.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
        content=json.loads(final.content)
        prefix=actor.tokenizer.decode(calls[0]['input_ids'],skip_special_tokens=False)
        continuation=calls[1]['input_ids']
        physical=sum(u.get('completion_tokens',0)for u in usages)
        checks=dict(complete=final.extra['generation_status']=='complete',
            fixed_prefix_is_input=prefix.endswith(CLOSED_HEADER+ACTION_INPUT_PREFILL),
            partial_IDs_reused_exactly=continuation==calls[0]['input_ids']+ids,
            prefix_occurs_once_in_continuation=actor.tokenizer.decode(continuation).count(ACTION_INPUT_PREFILL)==1,
            empty_analysis_and_plan=content['analysis']==content['plan']=='',
            one_executable_command=len(content['commands'])==1 and 'PREFILL_READY'in content['commands'][0]['keystrokes'],
            aligned_physical_suffix_scores=len(final.completion_token_ids)==len(final.extra['target_logprobs'])==len(final.logprobs),
            no_synthetic_sampled_IDs=final.completion_token_ids[:len(ids)]==ids and physical==len(final.completion_token_ids),
            physical_charge_verified=physical==actor.returned_budget.used)
        proof=dict(at=datetime.now(timezone.utc).isoformat(),passed=all(checks.values()),checks=checks,
            API_calls=len(calls),physical_output_tokens=physical,charged=actor.returned_budget.used,
            actual_action=final.content,first_partial_tokens=len(ids),seconds=time.monotonic()-started,
            VM_calls=0,Fable_calls=0,full_task_gain_proven=False,provider_USD=None)
        (ROOT/'artifacts/action_prefill_actual_backend_probe_round56b_20261013.json').write_text(json.dumps(proof,indent=2)+'\n')
        print(json.dumps(proof))
    finally:
        await actor._client.aclose();release(claim['token'],'native-prefill-probe-terminal')


if __name__=='__main__':asyncio.run(main())
