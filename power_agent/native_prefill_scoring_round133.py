"""Score fixed next tokens by teacher forcing, without token_ids_logprob queries."""


async def next_token_logprobs(client,api_base,context,token_ids,*,batch_size=16,record=None):
    scores=[]
    for start in range(0,len(token_ids),batch_size):
        tokens=token_ids[start:start+batch_size]
        payload=dict(input_ids=[list(context)+[token] for token in tokens],
            sampling_params=dict(max_new_tokens=0,temperature=1.,top_p=1.,top_k=-1),
            return_logprob=True,logprob_start_len=[len(context)-1]*len(tokens))
        if record:record(dict(event='request',requested_output=0,payload=payload))
        response=await client.post(api_base.rstrip('/').removesuffix('/v1')+'/generate',json=payload,timeout=120.)
        response.raise_for_status();rows=response.json()
        if not isinstance(rows,list):rows=[rows]
        if record:record(dict(event='response',requested_output=0,usage=[row['meta_info'] for row in rows]))
        if len(rows)!=len(tokens):raise RuntimeError('Teacher-forced scoring returned the wrong batch size')
        for token,row in zip(tokens,rows,strict=True):
            meta=row['meta_info'];logprob,actual_token,*_=meta['input_token_logprobs'][-1]
            if meta['completion_tokens']!=0 or actual_token!=token:
                raise RuntimeError('Teacher-forced next-token probability is misaligned')
            scores.append(float(logprob))
    return scores
