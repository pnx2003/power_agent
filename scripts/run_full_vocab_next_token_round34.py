"""Once per-model, sixteen registered contexts, registered full-vocabulary logits."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time

from scripts.same_context_token_density_core_round32 import predictor_positions

ROOT=Path('/cpfs01/pnx/power_agent')
DEFAULT=ROOT/'artifacts/rl_full_vocab_next_token_diagnostic_midpoint_v2_round34_20261012/manifest.json'


def stamp():return datetime.now(timezone.utc).isoformat()


def loading_JSON_value(value):
    # HF5.2 returns nonempty missing_keys as a set; preserve structured evidence.
    if value is None or isinstance(value,(str,int,float,bool)):
        return value
    if isinstance(value,dict):
        return {key:loading_JSON_value(item)for key,item in value.items()}
    if isinstance(value,(list,tuple)):
        return [loading_JSON_value(item)for item in value]
    if isinstance(value,set):
        converted=[loading_JSON_value(item)for item in value]
        return sorted(converted,key=lambda item:json.dumps(item,sort_keys=True))
    raise TypeError('Unsupported structured loading-info type: '+type(value).__name__)


def readiness(manifest):
    path=Path(manifest['required_model_readiness_report'])
    proof=json.loads(path.read_text())if path.exists()else{}
    fields=('published_documented_starting_artifact_verified','RL500_provenance_verified',
        'tokenizer_ID_and_merge_parity_verified','shared_special_token_ids_verified','model_API_support_verified')
    files=[]
    for spec in manifest['models'].values():
        for expected in spec['weight_files']:
            actual=Path(spec['path'])/expected['file']
            size=actual.stat().st_size if actual.is_file()else None
            files.append(dict(path=str(actual),expected_bytes=expected['bytes'],actual_bytes=size,
                complete_final_file=size==expected['bytes']))
    return dict(path=str(path),ready=proof.get('passed')is True and all(proof.get(f)is True for f in fields)
        and all(item['complete_final_file']for item in files),
        evidence={f:proof.get(f)for f in fields},actual_files=files,
        historical_step0_byte_identity_verified=False)


def run(args):
    manifest=json.loads(args.manifest.read_text());role=args.role;model_spec=manifest['models'][role]
    proof=readiness(manifest)
    if not args.run:
        print(json.dumps(dict(phase='prepared_not_run',role=role,model_spec=model_spec,
            model_readiness=proof,source=manifest['source_snapshot'],model_GPU_API_VM_fit_calls=0,
            required_CUDA_VISIBLE_DEVICES=str(model_spec['physical_GPU']))));return
    for previous_path in manifest['prior_forward_terminal_reports']:
        previous=json.loads(Path(previous_path).read_text())
        if previous.get('phase')!='completed_one_role_same_context_scoring' or Path('/proc/'+str(previous['pid'])).exists():
            raise RuntimeError('Previous registered64 forward process not actually terminal; do not overlap')
    if not proof['ready']:raise RuntimeError('Published pair tokenizer/provenance/API or complete weight-file readiness unproved; no model load')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(model_spec['physical_GPU']):
        raise RuntimeError('Use only the predeclared physical GPU for this model role')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(key,None)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    directory=args.manifest.parent;report_path=directory/(role+'_full_vocab_forward_manifest.json')
    if report_path.exists():raise RuntimeError('This model-role forward already attempted; preserve results, no automatic replay')
    report=dict(pid=os.getpid(),started_at=stamp(),phase='loading_actual_local_checkpoint',role=role,
        model_spec=model_spec,readiness=proof,actor_API_VM_fit_calls=0,
        raw_temperature=1.,precision='common requested bfloat16 inference, raw full-vocabulary logits saved float32; actual parameter dtype readback pending; requested dtype is not historical precision',
        conditional_vocabulary_size=248320,operative_tokenizer_vocabulary_size=248077,
        historical_server_mask_and_processed_sampling_law_reconstructed=False,
        historical_step0_byte_identity_verified=False,
        processed_teacher_export_logprobs_used=False,context_retemplated=False,
        full_context_by_vocab_logits_allocated=False,maximum_target_logit_vectors_per_context=manifest['maximum_target_positions_per_context'],completed_rows=0,saved_vectors=0)
    def save():report['updated_at']=stamp();report_path.write_text(json.dumps(report,indent=2)+'\n')
    with report_path.open('x')as target:target.write(json.dumps(report,indent=2)+'\n')
    import torch
    import transformers
    from transformers import Qwen3_5ForConditionalGeneration
    report.update(torch_version=torch.__version__,transformers_version=transformers.__version__);save()
    model_path=Path(model_spec['path'])
    if not model_path.exists():raise RuntimeError('Actual reviewed local weights absent; never download implicitly')
    started=time.perf_counter()
    model,loading=Qwen3_5ForConditionalGeneration.from_pretrained(str(model_path),local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True)
    missing=loading_JSON_value(loading.get('missing_keys')or[]);unexpected=loading_JSON_value(loading.get('unexpected_keys')or[])
    mismatched=loading_JSON_value(loading.get('mismatched_keys')or[]);errors=loading_JSON_value(loading.get('error_msgs')or[])
    report.update(loading_missing_keys=missing,loading_unexpected_keys=unexpected,
        loading_mismatched_keys=mismatched,loading_error_msgs=errors,
        initial_MTP_ignored_by_HF_inherited_loader=True,
        missing_unused_visual_only=all(k.startswith('model.visual.')for k in missing));save()
    if unexpected or mismatched or errors or any(not k.startswith('model.visual.')for k in missing):
        raise RuntimeError('Do not silently initialize missing text/lm_head weights or remap checkpoint prefixes')
    # Read metadata of the actually loaded parameters before scoring.
    # Requested BF16 does not by itself prove each F32-exported tensor cast.
    from collections import Counter
    parameters=dict(model.named_parameters())
    language={name:parameter for name,parameter in parameters.items()
        if name.startswith('model.language_model.') or name=='lm_head.weight'}
    exported_F32=[]
    for name in manifest['initial_exported_F32_language_tensor_names']:
        parameter=parameters.get(name)
        if parameter is None:
            raise RuntimeError('Loaded language parameter absent from dtype readback: '+name)
        exported_F32.append(dict(name=name,published_initial_export_dtype='F32',
            published_RL500_export_dtype='BF16',actual_loaded_dtype=str(parameter.dtype),
            shape=list(parameter.shape),device=str(parameter.device)))
    report.update(actual_language_and_head_parameter_count=len(language),
        actual_language_and_head_dtype_counts=dict(Counter(str(p.dtype)for p in language.values())),
        actual_all_model_parameter_dtype_counts=dict(Counter(str(p.dtype)for p in parameters.values())),
        actual_initial_exported_F32_language_parameters=exported_F32,
        actual_model_keep_in_fp32_modules=sorted(model._keep_in_fp32_modules or []),
        actual_model_keep_in_fp32_modules_strict=sorted(model._keep_in_fp32_modules_strict or []),
        actual_dtype_readback_before_forward=True,historical_precision_reproduced=False)
    save()
    body=model.model.language_model.to('cuda:0').eval()
    head=model.lm_head.to('cuda:0').eval()
    model.requires_grad_(False)
    report.update(phase='saving_registered_full_vocab_target_logits',load_seconds=time.perf_counter()-started);save()
    rows=[json.loads(line)for line in Path(manifest['public_inputs']).open()]
    import numpy as np
    target_path=directory/(role+'_full_vocab_targets.jsonl')
    vector_dir=directory/(role+'_raw_logits');vector_dir.mkdir(exist_ok=False)
    try:
        with target_path.open('x')as target:
            for row_index,row in enumerate(rows):
                common={k:row[k]for k in ('task','canonical_group','fragment','member','record_index','exported_step','packet')}
                available=[t for t in row['registered_targets']if t['available']]
                if not row['scorable']or not available:
                    target.write(json.dumps(dict(common,phase='not_scored',role=role,targets=row['registered_targets'],not_scored_reason=row['not_scored_reason']))+'\n');continue
                ids=row['input_ids'];positions=[t['target_position']for t in available]
                predictors=predictor_positions(positions,[1]*len(ids))
                actual=torch.tensor([ids],device='cuda:0',dtype=torch.long);attention=torch.ones_like(actual)
                torch.cuda.synchronize();started=time.perf_counter()
                body_start=torch.cuda.Event(enable_timing=True);body_end=torch.cuda.Event(enable_timing=True)
                body_start.record()
                with torch.inference_mode():
                    hidden=body(input_ids=actual,attention_mask=attention,use_cache=False,
                        return_dict=True).last_hidden_state
                    body_end.record()
                    # Only the at-most-three registered predictor positions reach lm_head.
                    head_logits=head(hidden[0,predictors,:])
                    raw_logits=head_logits.float()
                    if list(raw_logits.shape)!=[len(available),manifest['model_vocabulary_size']]:
                        raise RuntimeError('Actual target full-vocabulary head output shape differs')
                    vectors=raw_logits.cpu().numpy()
                torch.cuda.synchronize();elapsed=time.perf_counter()-started
                outputs=[]
                for registered in row['registered_targets']:
                    if not registered['available']:
                        outputs.append(dict(registered,phase='unavailable_segment_no_substitution'));continue
                    index=available.index(registered);file=vector_dir/f'{row_index:02d}_{registered["segment"]}.npy'
                    with file.open('xb')as stream:np.save(stream,vectors[index],allow_pickle=False)
                    outputs.append(dict(registered,phase='saved_raw_full_vocab_logits',raw_logits=str(file),
                        predictor_position=registered['target_position']-1,shape=list(vectors[index].shape),dtype=str(vectors[index].dtype)))
                    report['saved_vectors']+=1
                output=dict(common,phase='scored',role=role,causal_input_tokens=len(ids),targets=outputs,
                    target_predictor_law='target t from hidden[t-1]',raw_temperature=1.,
                    full_context_by_vocab_logits_allocated=False,hidden_dtype=str(hidden.dtype),lm_head_output_dtype=str(head_logits.dtype),stored_logits_dtype=str(raw_logits.dtype),
                    model_forward_wall_seconds=elapsed,GPU_body_kernel_seconds=body_start.elapsed_time(body_end)/1000.,
                    actual_public_feedback4_in_input=False,mask_uncertainty=row['mask_uncertainty'])
                target.write(json.dumps(output)+'\n');target.flush()
                report.update(completed_rows=report['completed_rows']+1,last_forward_wall_seconds=elapsed,
                    cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated());save()
                del hidden,head_logits,raw_logits,vectors,actual,attention
        report.update(phase='completed_one_role_full_vocab_registered_targets',finished_at=stamp(),
            output=str(target_path),source_labels_joined=False,model_or_local_GPU_USD=None);save()
    except BaseException as error:
        report.update(phase='failed_no_automatic_retry',error_type=type(error).__name__,error=str(error));save();raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',type=Path,default=DEFAULT)
    parser.add_argument('--role',choices=('published_start','RL500'),required=True)
    parser.add_argument('--run',action='store_true',help='Only after root approves actual published checkpoint/weights/HF readiness')
    args=parser.parse_args()
    try:
        run(args)
    except BaseException as error:
        # Keep real loading errors alongside the once-attempt record too.
        attempted=args.manifest.parent/(args.role+'_full_vocab_forward_manifest.json')
        if args.run and attempted.exists():
            retained=json.loads(attempted.read_text())
            if retained.get('pid')==os.getpid():
                retained.update(phase='failed_no_automatic_retry',updated_at=stamp(),
                    error_type=type(error).__name__,error=str(error))
                attempted.write_text(json.dumps(retained,indent=2)+'\n')
        raise
