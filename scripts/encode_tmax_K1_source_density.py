"""One frozen local encoding of prepared source-NCE inputs; no source labels."""
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from scripts.tmax_K1_source_public_renderer import input_ids, NAMES

ROOT = Path('/cpfs01/pnx/power_agent')
OUT = ROOT / 'artifacts/tmax_K1_source_density_round27_20261012'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def main():
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
        os.environ.pop(key, None)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '1'
    path = OUT / 'embedding_manifest.json'
    assert not path.exists(), 'One encoding only; preserve existing result'
    protocol = json.loads((OUT / 'protocol.json').read_text())
    encoder = protocol['encoder']
    rows = [json.loads(x) for x in (OUT / 'public_first_head_features.jsonl').read_text().splitlines()]
    unique, lookup, mapping = [], {}, []
    for row in rows:
        key = json.dumps(row['sections'], sort_keys=True, ensure_ascii=False)
        if key not in lookup:
            lookup[key] = len(unique)
            unique.append(row['sections'])
        mapping.append(lookup[key])
    assert len(rows) == 6629 and len(unique) == 6509
    report = dict(pid=os.getpid(), started_at=stamp(), phase='waiting_GPU_free_memory',
        actor_calls=0, model_API_calls=0, source_labels_read=False, model_fit=False,
        representation_trainable=False, service_changed=False, physical_gpu=1,
        configuration=encoder, feature_ids=[r['feature_id'] for r in rows],
        unique_public_inputs=len(unique), expanded_rows=len(rows), completed_unique_inputs=0,
        protocol=str(OUT/'protocol.json'), renderer_schema=str(OUT/'renderer_schema_before_fit.json'))
    def save():
        report['updated_at'] = stamp()
        path.write_text(json.dumps(report, indent=2)+'\n')
    save()
    while True:
        r = subprocess.run(['nvidia-smi','--id=1','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                           check=True,capture_output=True,text=True)
        free = int(r.stdout.strip())
        report['actual_preload_GPU_free_MiB'] = free
        save()
        if free >= 24 * 1024:
            break
        time.sleep(180)
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(encoder['model'], local_files_only=True, padding_side='left')
    started = time.perf_counter()
    token_ids, truncation = [], []
    actual = OUT / 'actual_unique_embedding_inputs.jsonl'
    with actual.open('w') as target:
        for i, public in enumerate(unique):
            ids, statistics = input_ids(tokenizer, public, protocol['rendering']['segment_token_caps'], protocol['rendering']['total_token_cap'])
            assert len(ids) <= protocol['rendering']['total_token_cap']
            assert all(statistics['segments'][n]['final_kept_tokens']==statistics['segments'][n]['segment_kept_tokens'] for n in ('instruction','initial_head'))
            token_ids.append(ids)
            truncation.append(dict(unique_input=i, **statistics))
            target.write(json.dumps(dict(unique_input=i, exact_input_token_ids=ids,
                decoded_exact_input=tokenizer.decode(ids, skip_special_tokens=False)),ensure_ascii=False)+'\n')
    np.save(OUT/'row_to_unique_input.npy', np.asarray(mapping,dtype=np.int64))
    (OUT/'all_truncation_statistics.json').write_text(json.dumps(truncation)+'\n')
    report.update(phase='loading_frozen_model', tokenizer_seconds=time.perf_counter()-started,
        total_actual_unique_tokens=sum(map(len,token_ids)),
        raw_segment_tokens={name:sum(t['segments'][name]['raw_tokens'] for t in truncation) for name in NAMES},
        per_segment_truncated_inputs={name:sum(t['segments'][name]['truncated'] for t in truncation) for name in NAMES},
        inputs_with_any_truncation=sum(any(s['truncated'] for s in t['segments'].values()) or t['global_truncated'] for t in truncation),
        all_actual_inputs_saved_before_source_label_read=True,
        inputs_with_global_truncation=sum(t['global_truncated'] for t in truncation),
        actual_inputs_finished_at=stamp(),exploratory_source_validation_previously_seen=True)
    save()
    started = time.perf_counter()
    model = AutoModel.from_pretrained(encoder['model'], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda:0').eval()
    model.requires_grad_(False)
    report.update(phase='encoding_public_first_response_feedback', model_load_seconds=time.perf_counter()-started)
    save()
    started = time.perf_counter()
    values = np.lib.format.open_memmap(OUT/'unique_head_embeddings.npy',mode='w+',dtype=np.float32,shape=(len(unique),2560))
    for offset in range(0,len(unique),2):
        entries=[dict(input_ids=x,attention_mask=[1]*len(x))for x in token_ids[offset:offset+2]]
        batch=tokenizer.pad(entries,padding=True,return_tensors='pt').to('cuda:0')
        assert bool(torch.all(batch['attention_mask'][:,-1] == 1))
        with torch.inference_mode():
            hidden = model(**batch,use_cache=False).last_hidden_state
            embedded = F.normalize(hidden[:,-1].float(),p=2,dim=1).cpu().numpy()
        assert np.isfinite(embedded).all()
        values[offset:offset+len(embedded)] = embedded
        if offset == 0 or (offset+len(embedded)) % 100 == 0 or offset+len(embedded)==len(unique):
            values.flush()
            report.update(completed_unique_inputs=offset+len(embedded),
                embedding_seconds=time.perf_counter()-started,
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated())
            save()
            print(json.dumps(dict(completed_unique_inputs=report['completed_unique_inputs'],
                total=len(unique),seconds=report['embedding_seconds'])),flush=True)
    assert np.allclose(np.linalg.norm(values,axis=1),1,atol=1e-5)
    np.save(OUT/'all_head_embeddings.npy', np.asarray(values)[np.asarray(mapping)])
    report.update(phase='complete_no_source_fit',finished_at=stamp(),
        embedding_seconds=time.perf_counter()-started, unit_norm_finite_passed=True,
        unique_shape=[len(unique),2560],expanded_shape=[len(rows),2560])
    save()


if __name__ == '__main__':
    main()
