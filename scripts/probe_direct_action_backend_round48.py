"""One billed native completion verifies closed-thought rendering on real35B."""
import os
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
import asyncio
from datetime import datetime,timezone
import json
from pathlib import Path
import time

from dotenv import load_dotenv
from power_agent.direct_action_reference_agent import DirectActionLLM,CLOSED_HEADER
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from scripts.shared_endpoint_actor_reservations import acquire,release

ROOT=Path('/cpfs01/pnx/power_agent')


async def main():
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']:os.environ.pop(key,None)
    api='http://109.22.128.152:18600/v1';claim=None
    while claim is None:
        claim=acquire(api,1,'direct-native-shape-round48','single-native-ABI-probe')
        if claim is None:await asyncio.sleep(5)
    actor=DirectActionLLM(model_name='Qwen/Qwen3.6-35B-A3B',api_base=api,
        tokenizer_path='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B',alpha=1.,proposal_temperature=1.,
        mcmc_steps=0,block_count=1,max_tokens=256,request_timeout_sec=40.)
    actor.configure_experience('',1.,1.);actor.returned_budget=ReturnedTokenBudget(256)
    calls=[];usage=[]
    async def request(r):calls.append(json.loads(r.content))
    async def response(r):
        await r.aread();d=r.json();usage.append(d.get('meta_info')or d.get('usage')or{})
    actor._client.event_hooks['request']=[request];actor._client.event_hooks['response']=[response]
    started=time.monotonic()
    try:
        result=await actor.call(prompt='Return only JSON for one terminal action: analysis="Inspect", plan="Print readiness", commands=[{"keystrokes":"printf READY\\n","duration":0.1}], task_complete=false.',
            message_history=[dict(role='system',content='You are a terminal agent. Always return valid action JSON, no markdown.')],
            sampling_temperature=1.,seed=2026104800)
        parsed=json.loads(result.content)
        prefix=actor.tokenizer.decode(calls[0]['input_ids'],skip_special_tokens=False)
        physical=sum(u.get('completion_tokens',0)for u in usage)
        proof=dict(at=datetime.now(timezone.utc).isoformat(),passed=(result.extra['generation_status']=='complete'
            and prefix.endswith(CLOSED_HEADER) and isinstance(parsed.get('commands'),list)
            and physical==actor.returned_budget.used),native_model_name=actor.model_name,
            closed_thought_header_sent=prefix.endswith(CLOSED_HEADER),generation_status=result.extra['generation_status'],
            actual_model_API_calls=len(calls),physical_returned_output_tokens=physical,
            budget_charged=actor.returned_budget.used,raw_returned_action=result.content,
            seconds=time.monotonic()-started,VM_calls=0,Fable_calls=0,
            no_full_task_gain_claim=True,provider_USD=None)
        (ROOT/'artifacts/direct_action_actual_backend_probe_round48_20261012.json').write_text(json.dumps(proof,indent=2)+'\n')
        print(json.dumps(proof))
    finally:
        await actor._client.aclose();release(claim['token'],'native-shape-probe-terminal')


if __name__=='__main__':asyncio.run(main())
