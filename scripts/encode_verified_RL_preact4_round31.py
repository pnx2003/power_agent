"""R31 fourth PREACTION frozen encoding on physical GPU2, no labels or fit."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

from scripts.tmax_fourth_preaction_public_renderer_round31 import input_ids, NAMES


def stamp():return datetime.now(timezone.utc).isoformat()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args();out=args.output
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(key,None)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='2':
        raise RuntimeError('Only reviewed physicalGPU2 encoding allowed; do not touch GPUs0/1')
    protocol=json.loads((out/'protocol.json').read_text());encoder=protocol['encoder']
    path=out/'embedding_manifest.json'
    if path.exists():raise RuntimeError('Encoding already attempted; no automatic retry')
    rows=[json.loads(x)for x in (out/'public_features.jsonl').read_text().splitlines()]
    if not rows:raise RuntimeError('No public features available; do not load model')
    unique,lookup,mapping=[],{},[]
    for row in rows:
        key=json.dumps(row['sections'],sort_keys=True,ensure_ascii=False)
        if key not in lookup:lookup[key]=len(unique);unique.append(row['sections'])
        mapping.append(lookup[key])
    report=dict(pid=os.getpid(),started_at=stamp(),phase='waiting_physical_GPU2_free_memory',
        physical_gpu=2, encoder_configuration=encoder, public_rows=len(rows),
        unique_public_inputs=len(unique),completed_unique_inputs=0,
        labels_read=False, validation_labels_read=False, fit_calls=0,
        actor_API_VM_calls=0,representation_trainable=False, service_changed=False,
        feature_ids=[r['feature_id']for r in rows])
    def save():report['updated_at']=stamp();path.write_text(json.dumps(report,indent=2)+'\n')
    save()
    while True:
        result=subprocess.run(['nvidia-smi','--id=2','--query-gpu=memory.free','--format=csv,noheader,nounits'],
            check=True,capture_output=True,text=True)
        free=int(result.stdout.strip());report['actual_preload_free_MiB']=free;save()
        if free>=24*1024:break
        time.sleep(180)
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel,AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(encoder['model'],local_files_only=True,padding_side='left')
    token_ids,statistics=[],[]
    with (out/'actual_unique_embedding_inputs.jsonl').open('x') as target:
        for i,sections in enumerate(unique):
            ids,stats=input_ids(tokenizer,sections,protocol['rendering']['segment_token_caps'],8192)
            token_ids.append(ids);statistics.append(dict(unique_input=i,**stats))
            target.write(json.dumps(dict(unique_input=i,exact_input_token_ids=ids,
                decoded_exact_input=tokenizer.decode(ids,skip_special_tokens=False)),ensure_ascii=False)+'\n')
    np.save(out/'row_to_unique_input.npy',np.asarray(mapping,dtype=np.int64))
    (out/'all_truncation_statistics.json').write_text(json.dumps(statistics)+'\n')
    report.update(phase='loading_frozen_encoder', all_actual_inputs_saved_before_any_labels=True,
        total_unique_encoder_tokens=sum(map(len,token_ids)),
        raw_segment_tokens={n:sum(s['segments'][n]['raw_tokens']for s in statistics)for n in NAMES},
        segment_truncated_inputs={n:sum(s['segments'][n]['truncated']for s in statistics)for n in NAMES},
        globally_truncated_inputs=sum(s['global_truncated']for s in statistics));save()
    started=time.perf_counter()
    model=AutoModel.from_pretrained(encoder['model'],local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:0').eval()
    model.requires_grad_(False)
    dimensions=model.config.hidden_size
    report.update(phase='encoding_public_prefixes',model_load_seconds=time.perf_counter()-started);save()
    started=time.perf_counter()
    values=np.lib.format.open_memmap(out/'unique_embeddings.npy',mode='w+',dtype=np.float32,
        shape=(len(unique),dimensions))
    for offset in range(0,len(unique),2):
        entries=[dict(input_ids=ids,attention_mask=[1]*len(ids))for ids in token_ids[offset:offset+2]]
        batch=tokenizer.pad(entries,padding=True,return_tensors='pt').to('cuda:0')
        with torch.inference_mode():
            hidden=model(**batch,use_cache=False).last_hidden_state
            embedded=F.normalize(hidden[:,-1].float(),p=2,dim=1).cpu().numpy()
        if not np.isfinite(embedded).all():raise RuntimeError('Nonfinite actual frozen vectors')
        values[offset:offset+len(embedded)]=embedded
        if offset==0 or (offset+len(embedded))%100==0 or offset+len(embedded)==len(unique):
            values.flush();report.update(completed_unique_inputs=offset+len(embedded),
                encoder_seconds=time.perf_counter()-started,cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated());save()
            print(json.dumps(dict(completed=report['completed_unique_inputs'],total=len(unique))),flush=True)
    np.save(out/'all_embeddings.npy',np.asarray(values)[np.asarray(mapping)])
    report.update(phase='complete_no_pair_fit',finished_at=stamp(),
        encoder_seconds=time.perf_counter()-started,shape=[len(rows),dimensions],
        unit_norm_finite_passed=bool(np.allclose(np.linalg.norm(values,axis=1),1,atol=1e-5)),
        local_GPU_USD=None);save()


if __name__=='__main__':main()
