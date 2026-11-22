"""Reviewable once-only two-model same-ID scoring, default prepare only."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time

from scripts.same_context_token_density_core_round32 import torch_selected_logprobs

ROOT=Path('/cpfs01/pnx/power_agent')
DEFAULT=ROOT/'artifacts/rl_published_pair_token_diagnostic_round32_20261012/manifest.json'


def stamp():return datetime.now(timezone.utc).isoformat()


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
    if not proof['ready']:raise RuntimeError('Published pair tokenizer/provenance/API or complete weight-file readiness unproved; no model load')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(model_spec['physical_GPU']):
        raise RuntimeError('Use only the predeclared physical GPU for this model role')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(key,None)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    directory=args.manifest.parent;report_path=directory/(role+'_forward_manifest.json')
    if report_path.exists():raise RuntimeError('This model-role forward already attempted; preserve results, no automatic replay')
    report=dict(pid=os.getpid(),started_at=stamp(),phase='loading_actual_local_checkpoint',role=role,
        model_spec=model_spec,readiness=proof,actor_API_VM_fit_calls=0,
        raw_temperature=1.,precision='common requested bfloat16 inference, float32 chunk logsumexp; initial48 exported F32 A_log/norm tensors cast, not historical precision',
        conditional_vocabulary_size=248320,operative_tokenizer_vocabulary_size=248077,
        historical_server_mask_and_processed_sampling_law_reconstructed=False,
        historical_step0_byte_identity_verified=False,
        processed_teacher_export_logprobs_used=False,context_retemplated=False,
        full_context_by_vocab_logits_allocated=False,chunk_target_tokens=64,completed_rows=0)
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
    missing=loading.get('missing_keys')or[];unexpected=loading.get('unexpected_keys')or[]
    mismatched=loading.get('mismatched_keys')or[];errors=loading.get('error_msgs')or[]
    report.update(loading_missing_keys=missing,loading_unexpected_keys=unexpected,
        loading_mismatched_keys=mismatched,loading_error_msgs=errors,
        initial_MTP_ignored_by_HF_inherited_loader=True,
        missing_unused_visual_only=all(k.startswith('model.visual.')for k in missing));save()
    if unexpected or mismatched or errors or any(not k.startswith('model.visual.')for k in missing):
        raise RuntimeError('Do not silently initialize missing text/lm_head weights or remap checkpoint prefixes')
    body=model.model.language_model.to('cuda:0').eval()
    head=model.lm_head.to('cuda:0').eval()
    model.requires_grad_(False)
    report.update(phase='scoring_registered_same_token_panel',load_seconds=time.perf_counter()-started);save()
    rows=[json.loads(line)for line in Path(manifest['public_inputs']).open()]
    target_path=directory/(role+'_conditional_token_scores.jsonl')
    try:
        with target_path.open('x')as target:
            for row in rows:
                common={k:row[k]for k in ('task','canonical_group','fragment','member','record_index','exported_step','packet','scorable','not_scored_reason')}
                if not row['scorable']:
                    target.write(json.dumps(dict(common,phase='not_scored',role=role))+'\n');continue
                ids=row['input_ids'];positions=[r['position']for r in row['selected_fourth_tokens']]
                mask=[1]*len(ids)
                actual=torch.tensor([ids],device='cuda:0',dtype=torch.long)
                attention=torch.ones_like(actual)
                torch.cuda.synchronize();started=time.perf_counter()
                body_start=torch.cuda.Event(enable_timing=True);body_end=torch.cuda.Event(enable_timing=True)
                body_start.record()
                with torch.inference_mode():
                    # No fourth public feedback is in input. Causal hidden[t-1]
                    # predicts the recorded target[t], including observed im_end.
                    hidden=body(input_ids=actual,attention_mask=attention,use_cache=False,
                        return_dict=True).last_hidden_state
                    body_end.record()
                    values,terminal=torch_selected_logprobs(hidden,head,ids,positions,mask,chunk=64)
                torch.cuda.synchronize();elapsed=time.perf_counter()-started
                body_seconds=body_start.elapsed_time(body_end)/1000.
                scored=[dict(item,logprob=value)for item,value in zip(row['selected_fourth_tokens'],values,strict=True)]
                segments={}
                for name in sorted({r['segment']for r in scored}):
                    numbers=[r['logprob']for r in scored if r['segment']==name]
                    segments[name]=dict(tokens=len(numbers),logprob_sum=sum(numbers),logprob_mean=sum(numbers)/len(numbers))
                output=dict(common,phase='scored',role=role,causal_input_tokens=len(ids),
                    selected_target_tokens=len(scored),target_predictor_law='target t from hidden[t-1]',
                    token_logprobs=scored,segment_totals=segments,termination_alternative_logprobs=terminal,
                    model_forward_wall_seconds=elapsed,GPU_body_kernel_seconds=body_seconds,
                    actual_public_feedback4_in_input=False,mask_uncertainty=row['mask_uncertainty'])
                target.write(json.dumps(output)+'\n');target.flush()
                report.update(completed_rows=report['completed_rows']+1,
                    last_forward_wall_seconds=elapsed,cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated());save()
                del hidden,actual,attention
        report.update(phase='completed_one_role_same_context_scoring',finished_at=stamp(),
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
        attempted=args.manifest.parent/(args.role+'_forward_manifest.json')
        if args.run and attempted.exists():
            retained=json.loads(attempted.read_text())
            if retained.get('pid')==os.getpid():
                retained.update(phase='failed_no_automatic_retry',updated_at=stamp(),
                    error_type=type(error).__name__,error=str(error))
                attempted.write_text(json.dumps(retained,indent=2)+'\n')
        raise
