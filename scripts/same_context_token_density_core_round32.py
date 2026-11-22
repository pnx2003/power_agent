"""Causal selected-token scoring math; no model loading, sampling or fit."""
import json
import re
import numpy as np


def identity(row):return (row['fragment'],row['member'],row['record_index'])


def token_array_from_raw_line(line,name):
    """Decode only an original token array, not future outcome/tool fields."""
    match=re.search(r'(?<!\\)"'+re.escape(name)+r'"\s*:\s*\[',line)
    if match is None:raise ValueError('Original token array is unavailable: '+name)
    return json.JSONDecoder().raw_decode(line[match.end()-1:])[0]


def fourth_spans(response_ids,public,end_id=248046,assistant_header=(248045,74455,198),newline=198):
    earlier=public['earlier_public_turns']
    if len(earlier)!=3:raise ValueError('Require exactly three observed prior public exchanges')
    cursor=earlier[-1]['response_stream_span']['feedback_end_exclusive']
    if response_ids[cursor:cursor+1]==[newline]:cursor+=1
    if response_ids[cursor:cursor+len(assistant_header)]!=list(assistant_header):
        raise ValueError('Original fourth assistant role boundary differs')
    start=cursor+len(assistant_header)
    end=response_ids.index(end_id,start)+1
    return dict(response_start_inclusive=start,response_end_exclusive=end,
        fourth_role_header_excluded=True,prior_public_exchange_spans=[t['response_stream_span']for t in earlier])


def body_positions(ids,start,end,think_open,think_close,newline=198,end_id=248046):
    """Retain reasoning/action/termination; explicitly exclude possible prefill."""
    cursor=start;excluded=[]
    if cursor<end and ids[cursor]==think_open:
        excluded.append(cursor);cursor+=1
        if cursor<end and ids[cursor]==newline:excluded.append(cursor);cursor+=1
    closing=next((i for i in range(cursor,end)if ids[i]==think_close),None)
    tokens=[]
    for pos in range(cursor,end):
        if ids[pos]==end_id:segment='observed_assistant_im_end'
        elif closing is not None and pos<closing:segment='reasoning'
        elif closing==pos:segment='think_close'
        else:segment='action_or_content'
        tokens.append(dict(position=pos,token_id=ids[pos],segment=segment))
    return tokens,dict(excluded_open_think_prefill_positions=excluded,
        opening_prefill_ownership_unverified=True,original_author_forced_token_mask_unavailable=True,
        no_mask_inference_from_exported_logprob_zeros=True,think_close_present=closing is not None)


def predictor_positions(target_positions,attention_mask):
    positions=np.asarray(target_positions,dtype=np.int64)
    mask=np.asarray(attention_mask,dtype=bool)
    if not len(positions):return positions
    if positions.min()<1 or positions.max()>=len(mask):raise ValueError('Target lacks its causal predecessor or exceeds available prefix')
    if not(mask[positions].all()and mask[positions-1].all()):raise ValueError('Never score a padding token or use padding as predecessor')
    return positions-1


def numpy_selected_logprobs(hidden,head,tokens,target_positions,attention_mask,chunk=64):
    """Small CPU reference: only requested hidden positions go through head."""
    targets=np.asarray(target_positions,dtype=np.int64)
    predictors=predictor_positions(targets,attention_mask)
    output=[]
    for offset in range(0,len(targets),chunk):
        p=predictors[offset:offset+chunk]
        logits=np.asarray(head(hidden[p]),dtype=np.float64)
        maximum=logits.max(axis=-1)
        normalization=maximum+np.log(np.exp(logits-maximum[:,None]).sum(axis=-1))
        chosen=np.asarray(tokens,dtype=np.int64)[targets[offset:offset+chunk]]
        output.extend((logits[np.arange(len(p)),chosen]-normalization).tolist())
    return output


def torch_selected_logprobs(hidden,lm_head,input_ids,target_positions,attention_mask,chunk=64):
    """Do not allocate logits for all context positions or all selected tokens."""
    import torch
    predictors=predictor_positions(target_positions,attention_mask)
    outputs=[];terminal=[]
    for offset in range(0,len(predictors),chunk):
        positions=torch.as_tensor(predictors[offset:offset+chunk],device=hidden.device,dtype=torch.long)
        states=hidden.index_select(1,positions)
        logits=lm_head(states.to(lm_head.weight.dtype)).float()[0]
        norm=torch.logsumexp(logits,dim=-1)
        selected=torch.as_tensor([input_ids[p]for p in target_positions[offset:offset+chunk]],
            device=logits.device,dtype=torch.long)
        actual=(logits.gather(1,selected[:,None])[:,0]-norm).cpu().tolist()
        outputs.extend(actual)
        for j,target in enumerate(target_positions[offset:offset+chunk]):
            if input_ids[target]==248046:
                terminal.append(dict(position=target,
                    im_end_logprob=float((logits[j,248046]-norm[j]).cpu()),
                    endoftext_logprob=float((logits[j,248044]-norm[j]).cpu())))
        del states,logits,norm
    return outputs,terminal
