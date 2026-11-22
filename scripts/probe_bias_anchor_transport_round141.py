"""Local mixed-request proof for restart-free centered-feature extraction."""
import asyncio
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import time

import httpx

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from power_agent.biased_anchor_features_round141 import centered_anchor_features
from scripts.shared_endpoint_actor_reservations import acquire,release

ART=ROOT/'artifacts';STATE=ART/'biased_anchor_transport_proof_round141_20261016.json'

def save(state):
    state['at']=datetime.now(timezone.utc).isoformat();p=STATE.with_suffix('.tmp');p.write_text(json.dumps(state,indent=2)+'\n');p.replace(STATE)

async def main():
    state=dict(pid=os.getpid(),phase='waiting_one_local_slot',requests=0,responses=0,known_input_tokens=0,known_output_tokens=0)
    save(state);claim=None
    while claim is None:
        claim=acquire('http://127.0.0.1:18610/v1',1,'biased-anchor-transport-round141','prefix-value-interface-proof')
        if claim is None:await asyncio.sleep(3)
    state['phase']='checking_real_mixed_batch';save(state)
    anchors=[32,33]+[1000+(199000*i)//255 for i in range(256)]
    previous=[json.loads(l) for l in (ART/'full_support_value_live_rpc_round138_20261016.jsonl').read_text().splitlines()]
    critic=next(r for r in previous if isinstance(r['response'],list))
    context=critic['payload']['input_ids'][0][:-1]
    ordinary=next(r for r in previous if isinstance(r['response'],dict))['payload']['input_ids']
    base=dict(max_new_tokens=1,temperature=1.,top_p=1.,top_k=-1,sampling_seed=2026106101)
    payload=dict(input_ids=[context,context,ordinary],sampling_params=[dict(base,logit_bias={str(a):100. for a in anchors}),dict(base,logit_bias={str(a):80. for a in anchors}),base],
        return_logprob=True,logprob_start_len=-1,top_logprobs_num=[len(anchors),len(anchors),8])
    try:
        state['requests']+=1;save(state);started=time.monotonic()
        async with httpx.AsyncClient(trust_env=False,timeout=120.) as client:
            response=await client.post('http://127.0.0.1:18610/generate',json=payload)
            response.raise_for_status();rows=response.json()
        state['responses']+=1;state['known_input_tokens']=sum(r['meta_info']['prompt_tokens'] for r in rows)
        state['known_output_tokens']=sum(r['meta_info']['completion_tokens'] for r in rows)
        features=[centered_anchor_features(r['meta_info']['output_top_logprobs'][0],anchors) for r in rows[:2]]
        difference=max(abs(a-b) for a,b in zip(*features));assert difference<.002
        normal={p[1] for p in rows[2]['meta_info']['output_top_logprobs'][0]};assert normal-set(anchors)
        assert all(r['meta_info']['completion_tokens']==1 for r in rows)
        (ART/'biased_anchor_transport_rpc_round141_20261016.json').write_text(json.dumps(dict(payload=payload,response=rows),indent=2)+'\n')
        state.update(phase='complete',passed=True,elapsed_seconds=time.monotonic()-started,anchor_count=len(anchors),bias_invariance_max_error=difference,
            ordinary_request_unbiased=True,server_restart_required=False,custom_processor_required=False,unsafe_token_ids_query_used=False,
            scope='Transport and row-centering identity only; no task success or value accuracy claim.')
        save(state)
    except BaseException as error:
        state.update(phase='error',error=dict(type=type(error).__name__,message=str(error)));save(state);raise
    finally:release(claim['token'],'bias_anchor_transport_proof_finished')

if __name__=='__main__':asyncio.run(main())
