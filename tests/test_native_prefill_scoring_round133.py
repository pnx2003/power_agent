import asyncio
import json
import math

import httpx
import pytest

from power_agent.native_prefill_scoring_round133 import next_token_logprobs


def test_every_anchor_uses_the_same_context_with_zero_generated_tokens():
    # A tiny conditional distribution. Earlier prompt-token scores deliberately
    # differ from the desired final-token scores, detecting position mistakes.
    distribution={3:.2,4:.3,5:.5};requests=[];events=[]
    def serve(request):
        payload=json.loads(request.content);requests.append(payload)
        assert 'token_ids_logprob' not in payload
        assert payload['sampling_params']['max_new_tokens']==0
        assert all(ids[:-1]==[101,102] for ids in payload['input_ids'])
        rows=[dict(output_ids=[],meta_info=dict(prompt_tokens=len(ids),completion_tokens=0,
            input_token_logprobs=[[-999.,102,None],[math.log(distribution[ids[-1]]),ids[-1],None]])) for ids in payload['input_ids']]
        return httpx.Response(200,json=rows)
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            return await next_token_logprobs(client,'http://model.test/v1',[101,102],[3,4,5],batch_size=2,record=events.append)
    result=asyncio.run(run())
    assert [math.exp(x) for x in result]==pytest.approx([.2,.3,.5])
    assert [len(p['input_ids']) for p in requests]==[2,1]
    assert [e['event'] for e in events]==['request','response','request','response']


def test_response_for_another_token_is_rejected():
    def serve(request):
        return httpx.Response(200,json=[dict(meta_info=dict(completion_tokens=0,input_token_logprobs=[[-1.,999,None]]))])
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            return await next_token_logprobs(client,'http://model.test',[101],[3])
    with pytest.raises(RuntimeError,match='misaligned'):asyncio.run(run())
