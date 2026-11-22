import copy
import math

import pytest

from scripts.audit_loop_aware_recipe_round184 import audit_chunked_reply


def fixture():
    first = list(range(8))*128
    prefix = [100,101]
    chunks = []
    for index,ids in enumerate([first,[248046]]):
        chunks.append(dict(payload=dict(input_ids=list(prefix),require_reasoning=True,top_logprobs_num=64,
            sampling_params=dict(temperature=.6 if index==0 else 1.,presence_penalty=0. if index==0 else 1.5,
                top_p=.95,top_k=20,min_p=0.,repetition_penalty=1.,sampling_seed=None,
                max_new_tokens=1024 if index==0 else 1,stop_token_ids=[248046])),
            response=dict(meta_info=dict(output_token_logprobs=[[math.log(.6),i,None] for i in ids],
                output_top_logprobs=[[[math.log(.6),i,None],[math.log(.36),88,None],[math.log(.04),89,None]] for i in ids],
                finish_reason=dict(type='length' if index==0 else 'stop')))))
        prefix.extend(ids)
    published=dict(completion_token_ids=first+[248046],base_logprobs=[math.log(.6/.96)]*1025,
                   proposal_logprobs=[math.log(.6/.96)]*1025)
    return chunks,published


def test_replay_aggregates_real_chunk_density_and_prefix_rule():
    wire,published=fixture()
    result=audit_chunked_reply(wire,published,reply_cap=1025)
    assert result['consistent'] and result['recovery_chunks']==1 and result['output_tokens']==1025


@pytest.mark.parametrize('mutation',['prefix','temperature','tokens','density'])
def test_replay_rejects_an_altered_path_or_policy(mutation):
    wire,published=copy.deepcopy(fixture())
    if mutation=='prefix':wire[1]['payload']['input_ids'][-1]=42
    elif mutation=='temperature':wire[1]['payload']['sampling_params']['temperature']=.6
    elif mutation=='tokens':published['completion_token_ids'][-1]=42
    else:published['proposal_logprobs'][-1]-=.1
    assert not audit_chunked_reply(wire,published,reply_cap=1025)['consistent']
