"""Read anchor logits through standard per-request logit_bias, without a restart.

Uniform bias on retained anchors and the log-softmax normalizer both cancel
under row centering. Check that all anchors were actually returned.
"""
import math

def centered_anchor_features(entries,anchors):
    by_id={int(row[1]):float(row[0]) for row in entries}
    if not set(anchors).issubset(by_id):raise RuntimeError('Not all biased anchors were returned in top logprobs')
    values=[by_id[a] for a in anchors];mean=sum(values)/len(values)
    return [x-mean for x in values]

async def anchor_features(client,api_base,contexts,anchors,*,bias=100.,record=None,timeout=120.):
    payload=dict(input_ids=contexts,return_logprob=True,logprob_start_len=-1,top_logprobs_num=len(anchors),
        sampling_params=dict(max_new_tokens=1,temperature=1.,top_p=1.,top_k=-1,sampling_seed=2026106101,
            logit_bias={str(a):bias for a in anchors}))
    if record:record(dict(event='request',payload=payload))
    response=await client.post(api_base.rstrip('/').removesuffix('/v1')+'/generate',json=payload,timeout=timeout)
    response.raise_for_status();rows=response.json()
    if not isinstance(rows,list):rows=[rows]
    if record:record(dict(event='response',usage=[r['meta_info'] for r in rows]))
    if len(rows)!=len(contexts):raise RuntimeError('Biased anchor batch returned the wrong number of rows')
    features=[]
    for row in rows:
        if row['meta_info']['completion_tokens']!=1:raise RuntimeError('Expected exactly one generated critic token')
        features.append(centered_anchor_features(row['meta_info']['output_top_logprobs'][0],anchors))
    return features,rows

async def variable_anchor_features(client,api_base,contexts,anchor_lists,*,bias=100.,record=None,timeout=120.):
    payload=dict(input_ids=contexts,return_logprob=True,logprob_start_len=-1,top_logprobs_num=[len(a) for a in anchor_lists],
        sampling_params=[dict(max_new_tokens=1,temperature=1.,top_p=1.,top_k=-1,sampling_seed=2026106101,
            logit_bias={str(a):bias for a in anchors}) for anchors in anchor_lists])
    if record:record(dict(event='request',payload=payload))
    response=await client.post(api_base.rstrip('/').removesuffix('/v1')+'/generate',json=payload,timeout=timeout)
    response.raise_for_status();rows=response.json()
    if not isinstance(rows,list):rows=[rows]
    if record:record(dict(event='response',usage=[r['meta_info'] for r in rows]))
    features=[]
    for row,anchors in zip(rows,anchor_lists,strict=True):
        if row['meta_info']['completion_tokens']!=1:raise RuntimeError('Expected one unused score token')
        features.append(centered_anchor_features(row['meta_info']['output_top_logprobs'][0],anchors))
    return features,rows
