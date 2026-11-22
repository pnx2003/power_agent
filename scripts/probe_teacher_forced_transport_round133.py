"""Small real prefilling check, sharing the original actor cap; no token-ID query."""
import asyncio
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time

import httpx

ROOT=Path('/cpfs01/pnx/power_agent');sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from power_agent.native_prefill_scoring_round133 import next_token_logprobs
from power_agent.prefix_value_decoding_round127 import success_probability
from scripts.shared_endpoint_actor_reservations import acquire,release

ART=ROOT/'artifacts';STATE=ART/'teacher_forced_transport_proof_round133_20261016.json'
ENDPOINT='http://127.0.0.1:18610/v1'

def save(data):
    temporary=STATE.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(STATE)

async def main():
    state=dict(phase='waiting_shared_slot',endpoint=ENDPOINT,at=datetime.now(timezone.utc).isoformat());save(state)
    claim=None;deadline=time.monotonic()+300
    while claim is None and time.monotonic()<deadline:
        claim=acquire(ENDPOINT,1,'teacher-forced-transport-proof-round133','prefix-value-prefill-proof')
        if claim is None:await asyncio.sleep(3)
    if claim is None:
        state['phase']='no_free_slot_no_model_call';save(state);return
    events=[]
    def record(event):
        events.append(event)
        with (ART/'teacher_forced_transport_rpc_round133_20261016.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')
    try:
        saved=json.loads((ART/'learned_prefix_value_features_round131_20261016/first_unanswered_request_reconstruction.json').read_text())
        context=saved['request']['input_ids']
        async with httpx.AsyncClient(trust_env=False) as client:
            scores=await next_token_logprobs(client,ENDPOINT,context,[32,33],record=record)
        old=json.loads((ART/'native_prefix_value_fidelity_round130_20261016'/(saved['candidate_id']+'.json')).read_text())
        usage=[m for e in events if e['event']=='response' for m in e['usage']]
        state.update(phase='passed',candidate_id=saved['candidate_id'],scores=scores,value=success_probability(*scores),old_fidelity_value=old['value'],
            requests=sum(e['event']=='request' for e in events),responses=sum(e['event']=='response' for e in events),
            known_input_tokens=sum(m['prompt_tokens'] for m in usage),known_output_tokens=sum(m['completion_tokens'] for m in usage),
            scope='Two teacher-forced labels for one historical prefix. No token_ids_logprob query, generated token, new task trajectory, or change to online policy.')
        save(state);print(json.dumps(state,indent=2))
    except BaseException as error:
        state.update(phase='error',error=dict(type=type(error).__name__,message=str(error)));save(state);raise
    finally:release(claim['token'],'teacher_forced_transport_proof_finished')

if __name__=='__main__':asyncio.run(main())
