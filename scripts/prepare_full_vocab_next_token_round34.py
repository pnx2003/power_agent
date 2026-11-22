"""Copy only root-registered exact contexts/positions; freeze zero-model plan."""
from datetime import datetime,timezone
import difflib
import json
from pathlib import Path
import shutil
from scripts.full_vocab_next_token_math_round34 import nonoperative_ids

ROOT=Path('/cpfs01/pnx/power_agent')
OUT=ROOT/'artifacts/rl_full_vocab_next_token_diagnostic_midpoint_v2_round34_20261012'
REG=ROOT/'artifacts/RL_exact_next_token_distribution_registration_midpoint_v2_round34_20261012.json'
PREVIOUS=ROOT/'artifacts/rl_published_pair_token_diagnostic_RL500_serialization_refill1_round32_20261012'
PYTHON=ROOT/'.venvs/qwen35_hf_transformers52_round32/bin/python'


def identity(row):return(row['canonical_group'],row['fragment'],row['member'],row['record_index'])


def main():
    if OUT.exists():raise RuntimeError('Preserve the once fixed R34 preparation')
    registration=json.loads(REG.read_text())
    lookup={identity(row):row for row in map(json.loads,Path(registration['source_fixed64_inputs']).open())}
    rows=[]
    for registered in registration['selected_rows']:
        old=lookup[identity(registered)];row=dict(old,registered_targets=registered['targets'])
        for target in registered['targets']:
            if target['segment']=='action_or_content_midpoint':
                content=[r for r in old['selected_fourth_tokens']if r['segment']=='action_or_content']
                observed=content[len(content)//2]if content else None
            else:observed=next((r for r in old['selected_fourth_tokens']if r['segment']==target['segment']),None)
            if target['available']:
                if observed is None or observed['position']!=target['target_position']or old['input_ids'][target['target_position']]!=target['observed_token_id']:
                    raise RuntimeError('Prospective registered target differs from original public metadata')
            elif observed is not None:raise RuntimeError('Registered absent segment exists; do not choose substitute')
        rows.append(row)
    assert len(rows)==16 and sum(t['available']for r in rows for t in r['registered_targets'])==46
    tokenizer_path=ROOT/'artifacts/RL500_same_context_metadata_preparation_round32_20261012/rl500_tokenizer.json'
    tokenizer=json.loads(tokenizer_path.read_text())
    base_ids=list(tokenizer['model']['vocab'].values());added_ids=[r['id']for r in tokenizer['added_tokens']]
    ids=nonoperative_ids(248320,base_ids,added_ids)
    assert len(set(added_ids))==33 and len(set(base_ids)|set(added_ids))==248077 and len(ids)==243
    OUT.mkdir();shutil.copyfile(REG,OUT/'registration.json')
    (OUT/'exact_public_token_inputs.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in rows))
    partition=dict(source_tokenizer=str(tokenizer_path),method='set(range(248320)) minus complete model.vocab IDs union all33 actual added-token IDs, no cutoff assumption',
        base_ID_count=len(set(base_ids)),operative_added_ID_count=len(set(added_ids)),added_ids=sorted(set(added_ids)),
        operative_ID_count=len(set(base_ids)|set(added_ids)),model_vocabulary_size=248320,
        nonoperative_ID_count=len(ids),nonoperative_ids=ids)
    (OUT/'tokenizer_ID_partition.json').write_text(json.dumps(partition,indent=2)+'\n')
    snapshot=OUT/'frozen_source';(snapshot/'scripts').mkdir(parents=True);(snapshot/'scripts/__init__.py').write_text('')
    files=['full_vocab_next_token_math_round34.py','verify_full_vocab_next_token_math_round34.py',
        'run_full_vocab_next_token_round34.py','summarize_full_vocab_next_token_round34.py','prepare_full_vocab_next_token_round34.py']
    for name in files:shutil.copyfile(ROOT/'scripts'/name,snapshot/'scripts'/name)
    shutil.copyfile(PREVIOUS/'frozen_source/scripts/same_context_token_density_core_round32.py',snapshot/'scripts/same_context_token_density_core_round32.py')
    previous=json.loads((PREVIOUS/'manifest.json').read_text())
    prior_reports=[ROOT/'artifacts/rl_published_pair_token_diagnostic_dtype_readback_round32_20261012/published_start_forward_manifest.json',PREVIOUS/'RL500_forward_manifest.json']
    manifest=dict(at=datetime.now(timezone.utc).isoformat(),phase='prepared_full_vocab_no_forward',
        source_snapshot=str(snapshot),registration=str(OUT/'registration.json'),root_registration=str(REG),
        public_inputs=str(OUT/'exact_public_token_inputs.jsonl'),tokenizer_ID_partition=str(OUT/'tokenizer_ID_partition.json'),
        models=registration['model_paths'],model_vocabulary_size=248320,
        required_model_readiness_report=previous['required_model_readiness_report'],
        initial_exported_F32_language_tensor_names=previous['initial_exported_F32_language_tensor_names'],
        prior_forward_terminal_reports=[str(path)for path in prior_reports],
        fixed_task_groups=16,selected_contexts=16,available_registered_targets=46,unavailable_reasoning_targets=2,
        maximum_target_positions_per_context=3,registered_segments=['reasoning','action_or_content','action_or_content_midpoint'],
        original_exact_input_ID_lists_preserved=True,source_labels_or_rewards_read=False,
        scorer_contract=dict(actual_reviewed_loader='HF5.2 Qwen3_5ForConditionalGeneration, inherited MTP ignore and unused vision missing only',
            requested_dtype='bfloat16',actual_dtype_readback_required=True,strict_language_and_head_loading=True,
            body='model.model.language_model',head='model.lm_head',use_cache=False,
            one_body_forward_per_registered_context=True,target_position_law='hidden[t-1]',
            maximum_lm_head_positions_per_context=3,stored_raw_logits_dtype='float32',
            CPU_normalization_dtype='float64',raw_temperature=1.,full_context_vocabulary_logits_allocated=False),
        expected_body_forwards_per_model=16,expected_full_vocab_vectors_per_model=46,
        outcome_based_selection=False,no_substitution=True,model_API_GPU_VM_fit_calls=0,
        actor_API_VM_download_fit_calls=0,launch_authorized=False,
        scope=registration['scope'],exploratory_previous_R32_density_results_seen=True)
    manifest['prospective_launch_commands']=[dict(role=role,CUDA_VISIBLE_DEVICES=str(spec['physical_GPU']),cwd=str(snapshot),
        argv=[str(PYTHON),'-m','scripts.run_full_vocab_next_token_round34','--manifest',str(OUT/'manifest.json'),'--role',role,'--run'],
        clear_environment=['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'])for role,spec in manifest['models'].items()]
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    before=(PREVIOUS/'frozen_source/scripts/run_same_context_token_density_round32.py').read_text().splitlines(True)
    after=(snapshot/'scripts/run_full_vocab_next_token_round34.py').read_text().splitlines(True)
    (OUT/'actual_reviewed_R32_to_R34_runner.diff').write_text(''.join(difflib.unified_diff(before,after,fromfile='reviewed_R32_actual_runner',tofile='R34_full_vocab_runner')))
    print(json.dumps(dict(manifest=str(OUT/'manifest.json'),contexts=16,targets=46,absent_reasoning=2,nonoperative_ID_count=len(ids),model_calls=0)))


if __name__=='__main__':main()
