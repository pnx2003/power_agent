"""Resume the paused endpoint after checkpoint/configuration and ordinary API checks.

Does not restart a server or replay the interrupted auxiliary feature query.
"""
import asyncio
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import sys
import time
import urllib.request

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
ART=ROOT/'artifacts';ENDPOINT='http://109.22.128.147:18600/v1'
PAUSE=ART/'prefix_value_paused_endpoints_round129_20261016.json'
STATE=ART/'remote147_recovery_round132_20261016.json'
RPC=ART/'remote147_recovery_rpc_round132_20261016.jsonl'

def save(path,data):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)

def get(route):
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(ENDPOINT.removesuffix('/v1')+route,timeout=3) as response:
        body=response.read()
        return json.loads(body) if route!='/health' else response.status

async def proof():
    from power_agent.prefix_value_decoding_round127 import PrefixValueLLM,tilted_probabilities
    from scripts.shared_endpoint_actor_reservations import acquire,release
    claim=acquire(ENDPOINT,1,'remote147-recovery-round132','ordinary-api-proof')
    if claim is None:raise RuntimeError('No shared slot available for recovery proof')
    os.environ.setdefault('OPENAI_API_KEY','local')
    model=PrefixValueLLM(model_name='Qwen/Qwen3.5-35B-A3B',api_base=ENDPOINT,
        tokenizer_path='/cpfs01/models/Qwen/Qwen3.5-35B-A3B',alpha=1.,proposal_temperature=1.,
        max_tokens=80000,mcmc_steps=0,direct_action_mode=False,action_prefill_mode=False)
    calls=[]
    def log(record):
        with RPC.open('a') as stream:stream.write(json.dumps(record)+'\n')
    async def sent(request):
        calls.append(dict(payload=json.loads(request.content)))
        log(dict(event='request',index=len(calls)-1,**calls[-1]))
    async def received(response):
        await response.aread();response.raise_for_status();data=response.json()
        rows=data if isinstance(data,list) else [data]
        calls[-1]['usage']=[r['meta_info'] for r in rows]
        log(dict(event='response',index=len(calls)-1,usage=calls[-1]['usage']))
    model._client.event_hooks.update(request=[sent],response=[received])
    class Usage:
        def add_meta(self,*args,**kwargs):pass
    async def generate(context):
        response=await model._client.post(ENDPOINT.removesuffix('/v1')+'/generate',json=dict(
            input_ids=context,sampling_params=dict(max_new_tokens=4,temperature=1.,top_p=1.,top_k=-1,sampling_seed=2026106101),return_logprob=True),timeout=120)
        return response.json()['output_ids']
    try:
        context=model.tokenizer.encode('<|im_start|>user\nReturn a JSON object with a command that prints 4.\n<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n',add_special_tokens=False).ids
        first=await generate(context)
        assert first
        candidates,log_p=await model._next_tokens(context+first,Usage())
        model.process_task='Return one JSON command that prints 4; no command has run.'
        values,_=await model._values(first,candidates,Usage())
        probabilities=tilted_probabilities(log_p,values,4.)
        assert len(candidates)==8 and all(math.isfinite(p) for p in log_p)
        assert all(0<=v<=1 for v in values) and math.isclose(sum(probabilities),1.)
        tail=await generate(context+first+[candidates[0]])
        assert tail
        return dict(passed=True,calls=len(calls),known_input_tokens=sum(m['prompt_tokens'] for c in calls for m in c['usage']),
            known_output_tokens=sum(m['completion_tokens'] for c in calls for m in c['usage']),
            scope='Recovery interface only: two4-token ordinary blocks, top8 prefill and16 A/B prefills. No task verifier, feature query, or change to formal80k reply limits.')
    finally:
        await model._client.aclose();release(claim['token'],'remote147_recovery_proof_finished')

def main():
    state=dict(pid=os.getpid(),phase='waiting_healthy_endpoint',endpoint=ENDPOINT)
    while True:
        state['at']=datetime.now(timezone.utc).isoformat()
        if ENDPOINT not in json.loads(PAUSE.read_text()):
            state['phase']='already_unpaused';save(STATE,state);return
        try:
            assert get('/health')==200
            info=get('/get_server_info')
            expected=dict(model_path='/cpfs01/models/Qwen/Qwen3.5-35B-A3B',tp_size=8,context_length=262144,dtype='bfloat16')
            mismatch={k:dict(expected=v,actual=info.get(k)) for k,v in expected.items() if info.get(k)!=v}
            if mismatch:
                state.update(phase='waiting_matching_configuration',mismatch=mismatch)
            else:
                save(ART/'qwen35_remote147_recovered_server_info_round132_20261016.json',info)
                state['phase']='checking_ordinary_native_and_prefill';save(STATE,state)
                state['proof']=asyncio.run(proof())
                assert get('/health')==200
                paused=json.loads(PAUSE.read_text());paused.pop(ENDPOINT,None);save(PAUSE,paused)
                state.update(phase='verified_and_unpaused',at=datetime.now(timezone.utc).isoformat())
                save(STATE,state);print(json.dumps(state),flush=True);return
        except (OSError,AssertionError) as error:
            if state['phase']=='checking_ordinary_native_and_prefill':
                state.update(phase='proof_failed_needs_review',error=str(error));save(STATE,state);raise
            state.update(phase='waiting_healthy_endpoint',last_error=str(error))
        except Exception as error:
            state.update(phase='proof_failed_needs_review',error=str(error));save(STATE,state);raise
        save(STATE,state);time.sleep(45)

if __name__=='__main__':main()
