"""Prepare the registered same-token diagnostic panel without outcome joins."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil

from scripts.same_context_token_density_core_round32 import identity,token_array_from_raw_line,fourth_spans,body_positions

ROOT=Path('/cpfs01/pnx/power_agent')
PACKET=ROOT/'artifacts/tmax_preact4_packet_round31_20261012'
OLD=ROOT/'artifacts/tmax_verified_rollout_expansion_round30_20261012'
OUT=ROOT/'artifacts/rl_same_context_diagnostic_round32_20261012'
REGISTRATION=ROOT/'artifacts/RL_same_context_panel_registration_round32_20261012.json'
SOURCE_FILES=['same_context_token_density_core_round32.py','prepare_same_context_token_density_round32.py',
    'run_same_context_token_density_round32.py','verify_same_context_token_density_cpu_round32.py']


def main():
    if OUT.exists():raise RuntimeError('Preserve the once registered prepared panel')
    registration=json.loads(REGISTRATION.read_text());split=json.loads((PACKET/'split_metadata.json').read_text())
    plan=json.loads((PACKET/'protocol.json').read_text())
    fragments=plan.get('fragment_list')or plan.get('fragments')
    if fragments is None:
        fragments=sorted(p.name for p in PACKET.iterdir()if(p/'row_metadata_new.jsonl').exists())
    metadata=[]
    for row in map(json.loads,(PACKET/'old_dev_preact4_metadata.jsonl').open()):
        metadata.append(dict(row,packet='old',public_file=str(PACKET/'old_dev_public_preact4.jsonl'),
            raw_file=str(OLD/row['fragment']/'raw_rollout_rows.jsonl'),
            raw_metadata_file=str(OLD/row['fragment']/'row_metadata.jsonl'),
            causal_available=row.get('available',False)))
    for fragment in fragments:
        for row in map(json.loads,(PACKET/fragment/'row_metadata_new.jsonl').open()):
            metadata.append(dict(row,packet='new',public_file=str(PACKET/fragment/'public_preact4_new.jsonl'),
                raw_file=str(PACKET/fragment/'raw_new_rollout_rows.jsonl'),
                raw_metadata_file=str(PACKET/fragment/'row_metadata_new.jsonl'),
                causal_available=row.get('public_feature_available',False)))
    selected=[];unavailable_tasks=[]
    for cluster in registration['selected_canonical_task_groups']:
        for task in registration['task_members'][cluster]:
            eligible=[r for r in metadata if r['task_ids']==[task]and r['causal_available']]
            if not eligible:
                unavailable_tasks.append(dict(task=task,canonical_group=cluster,reason='no_complete_fourth_public_prefix'));continue
            phase=max((r['fragment'],r['step'])for r in eligible)
            phase_rows=sorted([r for r in eligible if(r['fragment'],r['step'])==phase],key=identity)
            for row in phase_rows[:registration['rows_per_original_task']]:
                selected.append(dict(row,task=task,canonical_group=cluster))
    keys={identity(r):r for r in selected}
    public_lookup={}
    for path in {r['public_file']for r in selected}:
        for row in map(json.loads,Path(path).open()):
            if identity(row)in keys:public_lookup[identity(row)]=row
    # The actual local special-token metadata is a constructor/parser aid;
    # both real models are gated on separate authoritative tokenizer parity.
    tokenizer=json.loads((Path('/cpfs01/models/Qwen/Qwen3.5-9B')/'tokenizer_config.json').read_text())
    special={v['content']:int(k)for k,v in tokenizer['added_tokens_decoder'].items()}
    prepared={}
    for raw_path in {r['raw_file']for r in selected}:
        sample=next(r for r in selected if r['raw_file']==raw_path)
        with Path(raw_path).open()as raw,Path(sample['raw_metadata_file']).open()as meta:
            for line,meta_line in zip(raw,meta,strict=True):
                record=json.loads(meta_line);key=identity(record)
                if key not in keys:continue
                chosen=keys[key]
                prompt=token_array_from_raw_line(line,'prompt_tokens')
                response=token_array_from_raw_line(line,'response_tokens')
                spans=fourth_spans(response,public_lookup[key],end_id=special['<|im_end|>'])
                if spans['response_end_exclusive']!=chosen['preaction4_response_token_end_exclusive']:
                    raise RuntimeError('Fourth boundary differs from already registered public parser')
                ids=prompt+response[:spans['response_end_exclusive']]
                absolute_start=len(prompt)+spans['response_start_inclusive']
                targets,uncertainty=body_positions(ids,absolute_start,len(ids),
                    special['<think>'],special['</think>'],end_id=special['<|im_end|>'])
                available=len(ids)<=registration['max_context_tokens']
                prepared[key]=dict(task=chosen['task'],canonical_group=chosen['canonical_group'],
                    fragment=chosen['fragment'],member=chosen['member'],record_index=chosen['record_index'],
                    packet=chosen['packet'],exported_step=chosen['step'],
                    raw_source=raw_path,prompt_tokens=len(prompt),
                    causal_prefix_through_fourth_length=len(ids),scorable=available,
                    not_scored_reason=None if available else 'registered8192_full_context_cap_exceeded_no_prefix_deletion',
                    input_ids=ids if available else None,selected_fourth_tokens=targets if available else [],
                    target_count_if_uncapped=len(targets),response_spans=spans,mask_uncertainty=uncertainty,
                    fourth_feedback_or_grader_tokens_in_input=False,raw_label_and_future_tool_fields_accessed=False)
    if set(prepared)!=set(keys):raise RuntimeError('Registered selected source identities unavailable; do not substitute')
    OUT.mkdir()
    rows=[prepared[identity(r)]for r in selected]
    (OUT/'exact_public_token_inputs.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in rows))
    shutil.copyfile(REGISTRATION,OUT/'panel_registration.json')
    frozen=OUT/'frozen_source';(frozen/'scripts').mkdir(parents=True);(frozen/'scripts/__init__.py').write_text('')
    for file in SOURCE_FILES:shutil.copyfile(ROOT/'scripts'/file,frozen/'scripts'/file)
    manifest=dict(at=datetime.now(timezone.utc).isoformat(),phase='prepared_no_forward',
        registration=str(OUT/'panel_registration.json'),source_snapshot=str(frozen),
        public_inputs=str(OUT/'exact_public_token_inputs.jsonl'),fixed_task_clusters=16,
        selected_rows=len(rows),scorable_rows=sum(r['scorable']for r in rows),
        not_scored_rows=sum(not r['scorable']for r in rows),unavailable_tasks=unavailable_tasks,
        source_metadata_rows=len(metadata),outcome_label_files_opened=False,
        no_context_deletion_or_task_substitution=True,model_CPU_GPU_API_VM_fit_calls=0,
        models=dict(pre_RL=dict(repo='hamishivi/Qwen3.5-9B',path=str(ROOT/'artifacts/rl_same_context_models_round32_20261012/hamishivi_initial'),physical_GPU=3),
            RL500=dict(repo='allenai/tmax-9b',revision='step_500',path=str(ROOT/'artifacts/rl_same_context_models_round32_20261012/allenai_step500'),physical_GPU=4)),
        scorer_contract=dict(class_name='Qwen3_5ForConditionalGeneration',framework_minimum='transformers5.2.0',
            body='model.model.language_model',head='model.lm_head',forward_dtype='bfloat16',
            head_token_chunk=64,causal_target_position='t uses hidden[t-1]',use_cache=False,
            full_context_by_vocab_logits_allocated=False,raw_temperature=1.),
        required_model_readiness_report=str(ROOT/'artifacts/rl_same_context_models_round32_20261012/model_tokenizer_readiness.json'),
        run_requires_root_review_and_readiness=True,
        scope='Fixed teacher contexts, uncertain forced/stopping law. Conditional token distribution change only, not full trajectory IS/current35B Q or return.',
        output_prefix=str(OUT/'conditional_density'))
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(manifest=str(OUT/'manifest.json'),rows=len(rows),scorable=manifest['scorable_rows'],
        capped_not_scored=manifest['not_scored_rows'],outcome_files_opened=False,model_calls=0)))


if __name__=='__main__':main()
