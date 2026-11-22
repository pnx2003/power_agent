"""Measure request-local presence state from matched one-step native log odds.

Synthetic short text only; no benchmark actions or verifier access.
"""
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import sys

import httpx

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from power_agent.native_request_slots_round348 import native_request_slot

R=ROOT/'artifacts/progress_exploration_round355_20261025/presence_scope_round369'
ENDPOINTS=[f'http://109.22.128.{n}:18600' for n in (167,160,170,139,147,161,149,168)]


def logprobs(rows):
    return {int(row[1]):float(row[0]) for row in rows}


def relative_shift(left,right,token):
    """Normalization cancels when taking log odds against unchanged tokens."""
    if token not in left or token not in right:
        return None
    shifts=[(left[token]-left[other])-(right[token]-right[other])
            for other in left.keys()&right.keys() if other!=token]
    return statistics.median(shifts) if shifts else None


async def probe(client,endpoint,prefix):
    records=[]
    async def request(ids,penalty,count):
        payload=dict(input_ids=ids,return_logprob=True,logprob_start_len=len(ids)-1,
            top_logprobs_num=64,return_text_in_logprobs=False,
            sampling_params=dict(temperature=1.,presence_penalty=penalty,top_p=.95,top_k=20,
                min_p=0.,repetition_penalty=1.,max_new_tokens=count,sampling_seed=369,
                stop_token_ids=[248046,248044],skip_special_tokens=False,no_stop_trim=True))
        async with native_request_slot(endpoint,'presence_scope369',len(records)+1):
            response=await client.post(endpoint+'/generate',json=payload)
        response.raise_for_status()
        result=response.json()
        records.append(dict(request=payload,response=result))
        return result['meta_info']
    try:
        whole=await request(prefix,.5,2)
        token=int(whole['output_token_logprobs'][0][1])
        continued=await request(prefix+[token],.5,1)
        zero=await request(prefix+[token],0.,1)
        original=logprobs(whole['output_top_logprobs'][1])
        segmented=logprobs(continued['output_top_logprobs'][0])
        no_presence=logprobs(zero['output_top_logprobs'][0])
        shift=relative_shift(segmented,original,token)
        prompt_shift=relative_shift(segmented,no_presence,token)
        return dict(endpoint=endpoint,records=records,previous_output_token=token,
            segmented_minus_continuous_log_odds=shift,prompt_presence_minus_zero_log_odds=prompt_shift,
            request_local_state_observed=shift is not None and prompt_shift is not None
                and abs(shift-.5)<.1 and abs(prompt_shift)<.1)
    except (httpx.HTTPError,KeyError,IndexError) as exc:
        return dict(endpoint=endpoint,records=records,error=type(exc).__name__,request_local_state_observed=False)


async def run():
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained('/cpfs01/models/Qwen/Qwen3.5-35B-A3B',trust_remote_code=True)
    prefix=tokenizer.encode(' a'*32,add_special_tokens=False)
    async with httpx.AsyncClient(trust_env=False,timeout=120) as client:
        rows=await asyncio.gather(*(probe(client,e,prefix) for e in ENDPOINTS))
    R.mkdir(parents=True,exist_ok=True)
    (R/'raw.json').write_text(json.dumps(rows,indent=2)+'\n')
    summary=dict(at=datetime.now(timezone.utc).isoformat(),synthetic_probe=True,benchmark_grades=0,
        endpoints=[{k:v for k,v in r.items() if k!='records'} for r in rows],
        requests=sum(len(r['records']) for r in rows),
        observed_endpoints=sum(r['request_local_state_observed'] for r in rows),
        note='A staged sham is required: changing request boundaries can change the effective presence history even at identical numeric parameters.')
    (R/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))


if __name__=='__main__':
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
        os.environ.pop(key,None)
    asyncio.run(run())
