"""Frozen label-free representation of real immutable boundary4 snapshots."""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from scripts.prepare_paired_head_embeddings import MODEL, ROOT

SOURCE=ROOT/'artifacts/paired_boundary4_value_training_20261012/features.jsonl'
OUTPUT=ROOT/'artifacts/paired_boundary4_embeddings_round24_20261012'


def segments(row):
    history=[dict(commands=t['commands'], observation=t['observation']) for t in row['input_public_history']]
    response=row['current_raw_response']
    return ['Public task and starting prompt:\n'+row['publicroot'],
        '\nCompleted public tool history before this response:\n'+json.dumps(history,ensure_ascii=False),
        '\nCurrent paid assistant response, not yet executed:\n'+json.dumps(
            dict(reasoning_content=response.get('reasoning_content'),content=response.get('content')),ensure_ascii=False)]


def main():
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel,AutoTokenizer
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='1':raise RuntimeError('Use only GPU1; existing RRM uses GPU0')
    rows=[json.loads(s)for s in SOURCE.read_text().splitlines()]
    if not rows or any(r['split']!='training' or r['boundary_action_batches']!=4 for r in rows):
        raise ValueError('Only actual training pre-tool boundary4 snapshots')
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT/'input_features.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n'for r in rows))
    report=dict(at=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),phase='loading',
        source=str(SOURCE),model=str(MODEL),rows=len(rows),feature_ids=[r['feature_id']for r in rows],
        actor_calls=0,API_model_calls=0,labels_read=False,heldout_read=False,
        actor_policy_or_encoder_weights_trained=False,selector_fitted=False,
        representation_choice_after_development_outcomes_known=True,
        scope='Existing branch-local b/time guide-law snapshots; not common-midpoint resources or solo-promotion values',
        configuration=dict(task_tokens=2048,history_tokens=4096,current_response_tokens=2048,
            truncation='Task/current response retain first tokens; public history retains last tokens; fixed independent segment caps',
            padding='left',pooling='last nonpadding token',normalize='L2float32',batch_size=2,dtype='bfloat16',physical_gpu=1))
    def save():
        report['updated_at']=datetime.now(timezone.utc).isoformat()
        (OUTPUT/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    tokenizer=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,padding_side='left')
    sequences=[];lengths=[]
    for row in rows:
        tokens=[tokenizer.encode(s,add_special_tokens=False)for s in segments(row)]
        lengths.append([len(x)for x in tokens])
        sequences.append(tokens[0][:2048]+tokens[1][-4096:]+tokens[2][:2048])
    started=time.perf_counter()
    model=AutoModel.from_pretrained(str(MODEL),local_files_only=True,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').to('cuda:0').eval()
    model.requires_grad_(False)
    report.update(load_seconds=time.perf_counter()-started,phase='embedding',segment_raw_token_lengths=lengths,
        truncated_segments=sum(n>cap for ns in lengths for n,cap in zip(ns,[2048,4096,2048])))
    save();started=time.perf_counter();values=[]
    for offset in range(0,len(sequences),2):
        batch=tokenizer.pad([dict(input_ids=x,attention_mask=[1]*len(x))for x in sequences[offset:offset+2]],
                            padding=True,return_tensors='pt').to('cuda:0')
        with torch.inference_mode():
            encoded=model(**batch,use_cache=False)
            vector=F.normalize(encoded.last_hidden_state[:,-1].float(),p=2,dim=1).cpu().numpy()
        if not bool(torch.all(batch['attention_mask'][:,-1]==1)):raise ValueError('Incorrect final-token pooling')
        values.append(vector)
    values=np.concatenate(values)
    if not np.isfinite(values).all() or not np.allclose(np.linalg.norm(values,axis=1),1,atol=1e-5):
        raise ValueError('Embedding numeric validation failed')
    np.save(OUTPUT/'embeddings.npy',values)
    report.update(phase='complete_no_fit',shape=list(values.shape),embedding_seconds=time.perf_counter()-started,
                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
    save();print(json.dumps(dict(output=str(OUTPUT),shape=report['shape'],phase=report['phase'])))


if __name__=='__main__':main()
