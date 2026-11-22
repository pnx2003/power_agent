import asyncio
import math
from types import SimpleNamespace

import pytest

from power_agent.biased_anchor_features_round141 import centered_anchor_features,anchor_features

def test_uniform_anchor_bias_and_outside_normalizer_cancel_exactly():
    raw=[2.,-1.,.7,9.];anchors=[0,1,2]
    expected=[x-sum(raw[:3])/3 for x in raw[:3]]
    for bias in [0.,20.,80.,100.]:
        logits=[x+(bias if i in anchors else 0.) for i,x in enumerate(raw)]
        maximum=max(logits);logz=maximum+math.log(sum(math.exp(x-maximum) for x in logits))
        entries=[[x-logz,i,None] for i,x in enumerate(logits)]
        assert centered_anchor_features(entries,anchors)==pytest.approx(expected)

def test_batch_helper_counts_generated_tokens_and_rejects_incomplete_anchor_returns():
    calls=[];records=[]
    async def post(url,*,json,timeout):
        calls.append(json)
        row=dict(meta_info=dict(prompt_tokens=3,completion_tokens=1,output_top_logprobs=[[[-.2,32,None],[-1.2,33,None]]]))
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:[row,row])
    features,rows=asyncio.run(anchor_features(SimpleNamespace(post=post),'http://server/v1',[[1,2],[3,4]],[32,33],record=records.append))
    for feature in features:assert feature==pytest.approx([.5,-.5])
    assert 'custom_logit_processor' not in calls[0] and 'token_ids_logprob' not in calls[0]
    assert calls[0]['sampling_params']['logit_bias']=={'32':100.,'33':100.}
    assert len(records)==2 and sum(m['completion_tokens'] for m in records[1]['usage'])==2
    with pytest.raises(RuntimeError,match='Not all'):centered_anchor_features([[-.1,32,None]],[32,33])
