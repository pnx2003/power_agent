"""Frozen K1 semantic representation, public allowlist only; no labels or fitting."""
import json,os,subprocess,time
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent')
OUT=ROOT/'artifacts/public_K1_semantic_Q_round26_20261012'

def lines(path):return [json.loads(line)for line in Path(path).read_text().splitlines()]
def stamp():return datetime.now(timezone.utc).isoformat()

def prepare():
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(key,None)
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='1':raise RuntimeError('PhysicalGPU1 only, existing service unchanged')
    manifest=OUT/'embedding_manifest.json'
    if manifest.exists():raise RuntimeError('Representation already started; no silent duplicate encoding')
    protocol=json.loads((OUT/'protocol.json').read_text());configuration=protocol['embedding']
    source=lines(protocol['feature_source']);instructions={r['feature_id']:r['task_instruction']for r in lines(protocol['instruction_source'])}
    assert len(source)==60
    frozen=[]
    for row in source:
        assert row['resources']['no_next_response_cost_or_observation_used']is True
        turn=row['public_first_turn'];r=row['resources']
        sections=dict(instruction=instructions[row['parent_pair_feature_id']],
            executed_first_action=json.dumps(turn['commands'],ensure_ascii=False),
            actual_first_observation=json.dumps({k:turn[k]for k in ('pending_completion_after','terminal','timeout_occurred')})+'\n'+turn['observation'],
            resources=json.dumps(dict(common_remaining_tokens=r['common_remaining_tokens'],original_total_limit=r['original_total_limit'],exact_remaining_seconds='unknown'),ensure_ascii=False))
        frozen.append(dict(feature_id=row['feature_id'],parent_pair_feature_id=row['parent_pair_feature_id'],
            model=row['model'],resource_stratum=row['resource_stratum'],task=row['task'],group=row['group'],
            branch_role=row['branch_role'],planned_branch_weight=1/16,planned_task_weight=1/8,
            sections=sections,common_remaining_tokens=r['common_remaining_tokens'],original_total_limit=r['original_total_limit'],
            exact_remaining_seconds=None,public_source_feature_id=row['feature_id']))
    (OUT/'input_features.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n'for r in frozen))
    report=dict(pid=os.getpid(),started_at=stamp(),phase='waiting_GPU_free_memory',configuration=configuration,
        feature_ids=[r['feature_id']for r in frozen],rows=60,completed_rows=0,labels_read=False,
        heldout_read=False,actor_calls=0,model_API_calls=0,service_changed=False)
    def save():report['updated_at']=stamp();manifest.write_text(json.dumps(report,indent=2)+'\n')
    save()
    while True:
        query=subprocess.run(['nvidia-smi','--id=1','--query-gpu=memory.free','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True)
        free=int(query.stdout.strip());report['actual_preload_GPU_free_MiB']=free;save()
        if free>=configuration['min_free_GPU_GiB']*1024:break
        time.sleep(180)
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel,AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(configuration['model'],local_files_only=True,padding_side='left')
    headers=dict(instruction='Original public instruction:\n',executed_first_action='Executed first paid action:\n',
        actual_first_observation='Actual first public observation:\n',resources='Resources after first tools, before any next response:\n')
    all_ids=[];truncation=[];rendered=[]
    for row in frozen:
        ids=[];statistics={}
        for name,text in row['sections'].items():
            raw=tokenizer.encode(text,add_special_tokens=False);cap=configuration['segment_token_caps'][name];kept=raw[:cap]
            statistics[name]=dict(raw_tokens=len(raw),kept_tokens=len(kept),truncated=len(raw)>cap)
            ids.extend(tokenizer.encode(headers[name],add_special_tokens=False));ids.extend(kept)
            ids.extend(tokenizer.encode('\n\n',add_special_tokens=False))
        assert len(ids)<=configuration['total_token_cap']
        all_ids.append(ids);truncation.append(dict(feature_id=row['feature_id'],segments=statistics,total_tokens=len(ids)))
        rendered.append(dict(feature_id=row['feature_id'],exact_input_token_ids=ids,
            decoded_exact_input=tokenizer.decode(ids,skip_special_tokens=False)))
    (OUT/'actual_embedding_inputs.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n'for r in rendered))
    report.update(phase='loading_frozen_model',truncation=truncation,
        public_features_and_exact_inputs_finished_at=stamp(),raw_segment_tokenization_add_special_tokens=False)
    save();started=time.perf_counter()
    model=AutoModel.from_pretrained(configuration['model'],local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:0').eval()
    model.requires_grad_(False);report['load_seconds']=time.perf_counter()-started
    report['phase']='embedding_public_K1_states';save();started=time.perf_counter();vectors=[]
    for offset in range(0,len(all_ids),2):
        entries=[dict(input_ids=ids,attention_mask=[1]*len(ids))for ids in all_ids[offset:offset+2]]
        batch=tokenizer.pad(entries,padding=True,return_tensors='pt').to('cuda:0')
        assert bool(torch.all(batch['attention_mask'][:,-1]==1))
        with torch.inference_mode():
            states=model(**batch,use_cache=False).last_hidden_state
            values=F.normalize(states[:,-1].float(),p=2,dim=1).cpu().numpy()
        assert np.isfinite(values).all();vectors.append(values)
        report.update(completed_rows=offset+len(values),embedding_seconds=time.perf_counter()-started)
        save()
        if offset==0:print(json.dumps(dict(phase='first_batch_done',rows=len(values),seconds=report['embedding_seconds'])),flush=True)
    values=np.concatenate(vectors);assert values.shape==(60,2560)
    assert np.allclose(np.linalg.norm(values,axis=1),1,atol=1e-5)
    np.save(OUT/'K1_embeddings.npy',values)
    report.update(phase='complete_no_scalar_fit',shape=list(values.shape),norm_finite_passed=True,
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),finished_at=stamp(),
        rows_with_any_segment_truncation=sum(any(s['truncated']for s in t['segments'].values())for t in truncation))
    save();print(json.dumps(dict(phase=report['phase'],shape=report['shape'],embedding_seconds=report['embedding_seconds'])),flush=True)

if __name__=='__main__':prepare()
