"""Freeze root-registered16 same-paid prefix arms after actual native cleanup."""
import copy
from datetime import datetime,timezone
import difflib
import json
from pathlib import Path
import shutil
from harbor.models.trial.config import TrialConfig
from scripts.prepare_shared_prefix_late_preaction_fixed8_round31 import differences

ROOT=Path('/cpfs01/pnx/power_agent')
ORIGINAL=ROOT/'artifacts/single_tail_q36_source_round26_20261012'
NATIVE=ROOT/'artifacts/prefix128_native_source_round36_20261012'
SOURCE=ROOT/'artifacts/prefix128_actor_source_round36_20261012'
CONFIGS=ROOT/'artifacts/prefix128_controlled_configs_round36_20261012'
TRIALS=ROOT/'artifacts/prefix128_controlled_trials_round36_20261012'
REG=ROOT/'artifacts/prefix128_equal_paid_neutral_registration_round36_20261012.json'
NATIVE_REPORT=ROOT/'artifacts/round36_prefix128_native_c19_20261012/report.json'


def main():
    if SOURCE.exists()or CONFIGS.exists():raise RuntimeError('Preserve once prepared16 source/configs')
    proof=json.loads(NATIVE_REPORT.read_text());assert proof['passed']and proof['cleanup_complete']and proof['phase']=='completed'
    reg=json.loads(REG.read_text());assert len(reg['arm_endpoint_assignment'])==16
    shutil.copytree(NATIVE,SOURCE,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    files=['power_agent/prefix128_pair_judge_round36.py','scripts/prefix128_support_round36.py',
        'scripts/run_prefix128_trial_round36.py','scripts/prepare_prefix128_controlled_round36.py',
        'scripts/queue_prefix128_controlled_round36.py','scripts/verify_prefix128_controlled_round36.py']
    for name in files:shutil.copyfile(ROOT/name,SOURCE/name)
    shutil.copyfile(REG,SOURCE/'controlled_protocol_registration.json')
    original_rows={r['task']:r for r in json.loads((ORIGINAL/'driver-manifest.json').read_text())['trials']
        if r['name'].startswith('single-tail-heldout-')and r['arm']=='full_guide'}
    CONFIGS.mkdir();rows=[]
    for registered in reg['arm_endpoint_assignment']:
        old=original_rows[registered['task']];before=json.loads(Path(old['configuration']).read_text());after=copy.deepcopy(before)
        arm=registered['arm'];group=registered['public_instruction_group']
        name=f"prefix128-{arm}-{registered['task']}-q36-round36-20261012"
        after.update(trial_name=name,trials_dir=str(TRIALS))
        after['agent'].update(name='shared-prefix128-pair-judge',
            import_path='power_agent.prefix128_pair_judge_round36:Prefix128PairJudge')
        kwargs=after['agent']['kwargs']
        for key in('selector_mode','protocol_seconds','scorer_token_reserve','selection_seed'):kwargs.pop(key,None)
        kwargs.update(experience_index_path=str(SOURCE/'data/compiled_experiences.json'),
            api_base=registered['endpoint'],prefix_variant=arm,
            pair_judge_selection_seed=2026103601+104729*group,
            pair_judge_presentation_seed=2026103602+104729*group)
        assert kwargs['sampling_seed']==2026102691 and kwargs['total_token_limit']==8192
        TrialConfig.model_validate(after)
        path=CONFIGS/(name+'.json');path.write_text(json.dumps(after,indent=2)+'\n')
        rows.append(dict(copy.deepcopy(old),name=name,arm=arm,configuration=str(path),endpoint=registered['endpoint'],
            reserved_slots=1,public_task_input_snapshot=str(SOURCE/'task_public_inputs'/registered['task']),
            original_base_trial=old['name'],original_base_configuration=old['configuration'],
            configuration_differences=differences(before,after),prefix_variant=arm,
            labels_already_seen_exploratory=True,pilot_scope='all8alreadyseen_exploratory_equalpaid_control',
            acceptance_selection_seed=kwargs['pair_judge_selection_seed'],presentation_seed=kwargs['pair_judge_presentation_seed']))
    manifest=dict(at=datetime.now(timezone.utc).isoformat(),source_snapshot=str(SOURCE),
        original_Q36_source_snapshot=str(ORIGINAL),native_source_snapshot=str(NATIVE),required_native_canary=str(NATIVE_REPORT),
        protocol_seed_offline_proof=str(ROOT/'artifacts/prefix128_protocol_seed_full_adapter_offline_review_round36_20261012.json'),
        controlled_offline_proofs=[str(ROOT/f'artifacts/prefix128_controlled_{arm}_offline_review_round36_20261012.json')for arm in('pair_mh','same_paid_neutral')],
        root_protocol=str(ROOT/'artifacts/prefix128_pair_method_protocol_registration_round36_20261012.json'),
        registration=str(REG),frozen_guide=str(SOURCE/'data/compiled_experiences.json'),trials=rows,
        new_baselines=0,original_base8_reused=True,independent_realized_pools_across_arms=True,
        shared_slots_per_driver=1,per_endpoint_cap=4,aggregate_model_admission_cap=12,
        outcome_filename='single-tail-outcome.json',model_API_VM_actor_launch_authorized=False,
        native_actual_seed_scope='Old feasibility seed measured in nativecanary; exact registered proposal seed and effective-neutrality variants measured in full-hook offline checks, not a second nativeVM',
        mathematical_scope='Pair-dependent preference only; no scalar committor, invariant law or net-budget reward gain certificate')
    (SOURCE/'driver-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    old=(NATIVE/'power_agent/prefix128_pair_judge_round36.py').read_text().splitlines(True)
    new=(SOURCE/'power_agent/prefix128_pair_judge_round36.py').read_text().splitlines(True)
    (SOURCE/'native_to_controlled_actor.diff').write_text(''.join(difflib.unified_diff(old,new,fromfile='actual_native_oldseed_MH',tofile='new_registered_seed_effective_potentials')))
    backend=[p for folder in('power_agent','research')for p in(ORIGINAL/folder).rglob('*.py')]
    equal=len(backend)==77 and all(p.read_bytes()==(SOURCE/p.relative_to(ORIGINAL)).read_bytes()for p in backend)
    assert equal
    receipt=ROOT/'artifacts/prefix128_controlled_preparation_round36_20261012.json'
    receipt.write_text(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),phase='prepared_not_launched',
        manifest=str(SOURCE/'driver-manifest.json'),source_snapshot=str(SOURCE),configs=16,
        actual_native_passed_and_cleaned=True,original77_backends_byte_equal=equal,
        original_guide_byte_equal=(SOURCE/'data/compiled_experiences.json').read_bytes()==(ORIGINAL/'data/compiled_experiences.json').read_bytes(),
        exact_registered_endpoint_assignment=True,native_profile_and_clock_hooks_unchanged=True,
        new_base_actor_calls=0,model_API_VM_actor_calls=0,rows=rows),indent=2)+'\n')
    print(json.dumps(dict(artifact=str(receipt),configs=16,original77_equal=True,actor_launches=0)))


if __name__=='__main__':main()
