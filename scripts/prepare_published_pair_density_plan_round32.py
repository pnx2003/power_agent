"""Administrative published-pair revision; reuse exact registered IDs, no labels."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

ROOT=Path('/cpfs01/pnx/power_agent')
OLD=ROOT/'artifacts/rl_same_context_diagnostic_round32_20261012'
OUT=ROOT/'artifacts/rl_published_pair_token_diagnostic_round32_20261012'
WEIGHTS=ROOT/'artifacts/RL_published_pair_weights_round32_20261012'
PYTHON=ROOT/'.venvs/qwen35_hf_transformers52_round32/bin/python'
FILES=['same_context_token_density_core_round32.py','prepare_same_context_token_density_round32.py',
    'run_same_context_token_density_round32.py','verify_same_context_token_density_cpu_round32.py',
    'prepare_published_pair_density_plan_round32.py']


def main():
    if OUT.exists():raise RuntimeError('Published-pair plan already frozen; preserve it')
    original=json.loads((OLD/'manifest.json').read_text())
    plan=json.loads((WEIGHTS/'download_plan.json').read_text())
    OUT.mkdir()
    for filename in ('exact_public_token_inputs.jsonl','panel_registration.json'):
        shutil.copyfile(OLD/filename,OUT/filename)
        if(OUT/filename).read_bytes()!=(OLD/filename).read_bytes():
            raise RuntimeError('Administrative revision changed registered input bytes')
    snapshot=OUT/'frozen_source';(snapshot/'scripts').mkdir(parents=True)
    (snapshot/'scripts/__init__.py').write_text('')
    for filename in FILES:shutil.copyfile(ROOT/'scripts'/filename,snapshot/'scripts'/filename)
    specs={row['role']:row for row in plan['models']}
    models={}
    for role,original_role,gpu in [('published_start','initial',3),('RL500','RL500',4)]:
        spec=specs[original_role]
        models[role]=dict(repo=spec['repo'],revision=spec['revision'],path=str(WEIGHTS/original_role),
            physical_GPU=gpu,weight_files=[{k:row[k]for k in ('file','bytes')}for row in spec['files']])
    manifest=dict(original,at=datetime.now(timezone.utc).isoformat(),
        phase='published_checkpoint_revision_prepared_no_forward',
        registration=str(OUT/'panel_registration.json'),public_inputs=str(OUT/'exact_public_token_inputs.jsonl'),
        source_snapshot=str(snapshot),models=models,original_prepared_plan_preserved=str(OLD/'manifest.json'),
        input_and_registration_bytes_equal_to_original=True,
        required_model_readiness_report=str(WEIGHTS/'model_tokenizer_readiness.json'),
        expected_weight_files=5,expected_weight_bytes=plan['expected_file_bytes'],
        historical_step0_byte_identity_verified=False,
        published_start_scope='Published documented hamishivi starting repository, not byte-proven historical trainer step0',
        source_header_review=str(OLD/'independent_public_ID_and_weight_header_review.json'),
        source_tokenizer_review=str(ROOT/'artifacts/RL500_same_context_metadata_preparation_round32_20261012/CPU_tokenizer_and_provenance_readback.json'),
        actual_HF_CPU_support=str(ROOT/'artifacts/qwen35_isolated_transformers_support_round32_20261012/actual_isolated_CPU_support_readiness.json'),
        actual_HF_meta_constructor=str(ROOT/'artifacts/same_context_HF52_actual_meta_constructor_round32_20261012.json'),
        scope='Same recorded context conditional-token checkpoint difference. Full HF 248320-vocabulary unmasked temperature1 law; tokenizer operative248077. Not historical processed teacher likelihood, trajectory IS, RL-only causal effect, current35B value or agent gain.',
        output_prefix=str(OUT/'conditional_density'))
    manifest['scorer_contract'].update(
        forward_dtype='common requested bfloat16 inference; initial48 exported F32 A_log/norm tensors cast',
        historical_execution_precision_reproduced=False,
        model_vocabulary_size=248320,operative_tokenizer_vocabulary_size=248077,
        HF_inherited_MTP_ignore_used=True,actual_loading_text_and_head_missing_or_mismatched_forbidden=True,
        unused_visual_missing_allowed=True,no_visual_inputs=True)
    commands=[]
    for role,spec in models.items():
        commands.append(dict(role=role,CUDA_VISIBLE_DEVICES=str(spec['physical_GPU']),
            cwd=str(snapshot),argv=[str(PYTHON),'-m','scripts.run_same_context_token_density_round32',
                '--manifest',str(OUT/'manifest.json'),'--role',role,'--run'],
            clear_environment=['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'],
            launch_authorized=False))
    manifest['prospective_launch_commands']=commands
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    requirements=dict(passed=False,phase='pending_actual_complete_public_weight_readiness',
        required_report=manifest['required_model_readiness_report'],
        fields=['published_documented_starting_artifact_verified','RL500_provenance_verified',
            'tokenizer_ID_and_merge_parity_verified','shared_special_token_ids_verified','model_API_support_verified'],
        complete_five_final_filenames_and_exact_expected_bytes_required=True,
        actual_from_pretrained_loading_info_checked_during_run=True,
        historical_step0_byte_identity_verified=False,historical_step0_identity_not_required=True,
        real_model_GPU_API_VM_fit_calls=0)
    (OUT/'readiness_requirements.json').write_text(json.dumps(requirements,indent=2)+'\n')
    print(json.dumps(dict(manifest=str(OUT/'manifest.json'),source=str(snapshot),
        selected_rows=manifest['selected_rows'],input_bytes_preserved=True,real_model_GPU_API_VM_fit_calls=0)))


if __name__=='__main__':main()
