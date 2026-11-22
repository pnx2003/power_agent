"""Prepare five secondary-seed guides and reuse three original guides; no calls."""
import copy
import importlib.util
import json
import os
import random
import shutil
import sys
from pathlib import Path
from datetime import datetime,timezone

ROOT=Path('/cpfs01/pnx/power_agent')
OLD=ROOT/'artifacts/single_tail_q36_source_round26_20261012'
SOURCE=ROOT/'artifacts/single_guide_preselected_q36_source_round29_20261012'
PREPARED=ROOT/'artifacts/single_guide_preselected_q36_prepare_round29_20261012.json'
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'


def utc():return datetime.now(timezone.utc).isoformat()


def main():
    if PREPARED.exists():raise RuntimeError('Preparation already frozen; do not overwrite or change the declared assignment')
    shutil.copytree(OLD,SOURCE,ignore=shutil.ignore_patterns('__pycache__'))
    driver=SOURCE/'scripts/run_single_tail_fair_budget_trial.py'
    original_driver=driver.read_text()
    replacement=original_driver.replace("SOURCE = ROOT / 'artifacts/single_tail_q36_source_round26_20261012'",
        "SOURCE = ROOT / 'artifacts/single_guide_preselected_q36_source_round29_20261012'")
    replacement=replacement.replace('single_tail_fair_budget_constructor_preflight_round26_20261012',
        'single_guide_preselected_q36_constructor_preflight_round29_20261012')
    if replacement==original_driver:raise RuntimeError('Expected exact original administrative source line unavailable')
    driver.write_text(replacement)
    oldmanifest=json.loads((OLD/'driver-manifest.json').read_text())
    queue=json.loads((ROOT/'artifacts/single_tail_q36_fixed24_queue_round26_20261012.json').read_text())
    controls=sorted([r for r in queue['rows']if r['arm']=='full_guide'],key=lambda r:r['public_instruction_group'])
    configs=ROOT/'artifacts/single_guide_preselected_q36_configs_round29_20261012';configs.mkdir()
    rows=[];newitems=[];diffs=[]
    for old in controls:
        group=old['public_instruction_group'];seed=2026102601+104729*group
        rng=random.Random(seed);anchor=rng.randrange(2);role=1-anchor;acceptance_draw=rng.random()
        cfg=json.loads(Path(old['configuration']).read_text())
        assert cfg['agent']['kwargs']['selection_seed']==seed
        assert cfg['agent']['kwargs']['sampling_seed']==2026102691
        assert cfg['agent']['kwargs']['selector_mode']=='full_guide'
        outcome_path=Path(old['trial'])/'single-tail-outcome.json';outcome=json.loads(outcome_path.read_text())
        if not outcome.get('finished_at')or outcome.get('cleanup_complete')is not True:
            raise RuntimeError('Original guide not actually finalized/cleaned')
        if(outcome.get('official_execution')or{}).get('valid')is not True or outcome.get('effective_official_reward')is None:
            raise RuntimeError('Original guide official result cannot be reused')
        row=dict(task=old['task'],public_instruction_group=group,task_weight=.125,role=role,
            selection_seed=seed,anchor=anchor,unused_neutral_acceptance_draw=acceptance_draw,
            primary_decode_seed=2026102691,selected_decode_seed=(2026102691+role*104729)%(2**31-1),
            original_fullguide_configuration=old['configuration'],original_fullguide_outcome=str(outcome_path),
            source_labels_already_seen=True,arm='B_uncapped',fit_allowed=False)
        if role==0:
            row.update(phase='reused_original_primary_fullguide',new_actor_trial=False,
                trial=old['trial'],configuration=old['configuration'],name=old['name'],
                effective_official_reward=outcome['effective_official_reward'],actual_rpc_usage=outcome['actual_rpc_usage'])
        else:
            name=f"single-guide-preselected-{old['task']}-q36-round29-20261012"
            revised=copy.deepcopy(cfg)
            revised['trial_name']=name
            revised['trials_dir']=str(ROOT/'artifacts/single_guide_preselected_q36_trials_round29_20261012')
            revised['agent']['kwargs']['sampling_seed']=row['selected_decode_seed']
            revised['agent']['kwargs']['experience_index_path']=str(SOURCE/'data/compiled_experiences.json')
            changed=[]
            def compare(a,b,path=''):
                if isinstance(a,dict)and isinstance(b,dict):
                    for key in sorted(set(a)|set(b)):compare(a.get(key),b.get(key),(path+'.'if path else'')+key)
                elif a!=b:changed.append(dict(path=path,old=a,new=b))
            compare(cfg,revised)
            allowed={'trial_name','trials_dir','agent.kwargs.sampling_seed','agent.kwargs.experience_index_path'}
            assert {r['path']for r in changed}==allowed
            assert revised['agent']['kwargs']['sampling_seed']==2026207420
            assert revised['agent']['kwargs']['total_token_limit']==8192
            assert revised['agent']['kwargs']['protocol_seconds']==510
            assert revised['agent']['kwargs']['sampling_boundary_reserve_sec']==90
            assert not (Path(revised['trials_dir'])/name).exists()
            configpath=configs/(name+'.json');configpath.write_text(json.dumps(revised,indent=2)+'\n')
            item=copy.deepcopy(next(r for r in oldmanifest['trials']if r['name']==old['name']))
            item.update(name=name,configuration=str(configpath),reserved_slots=1,
                split='previously_observed_exploratory8',pilot_scope='Original Q36 actual fullguide transport/cleanup; unchanged native policy',
                ablation_arm='B_uncapped',preselected_role=1,selected_decode_seed=row['selected_decode_seed'])
            newitems.append(item)
            row.update(phase='queued_after_root_review',new_actor_trial=True,name=name,configuration=str(configpath),
                endpoint=revised['agent']['kwargs']['api_base'],reserved_slots=1,
                trial=str(Path(revised['trials_dir'])/name),pid=None,
                argv_after_root_review=['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python',str(driver),'--name',name,'--launch'])
            diffs.append(dict(task=old['task'],differences=changed))
        rows.append(row)
    assert [r['role']for r in rows]==[1,1,0,0,1,1,1,0]
    assert len(newitems)==5 and len(rows)==8
    manifest=copy.deepcopy(oldmanifest)
    manifest.update(at=utc(),phase='prepared_no_launch',source_snapshot=str(SOURCE),source_protocol=str(SOURCE/'protocol.json'),
        frozen_guide=str(SOURCE/'data/compiled_experiences.json'),trials=newitems,
        ablation='Preselected uncapped fullguide seed mixture; no unused generated head',
        original_guide_bytes_equal=(SOURCE/'data/compiled_experiences.json').read_bytes()==(OLD/'data/compiled_experiences.json').read_bytes())
    (SOURCE/'driver-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    protocol=dict(at=utc(),phase='frozen_before_new_actor_outcomes',arm='B_uncapped',rows=rows,
        selection_seed_master=2026102601,selection_seed_rule='master+104729*original_public_instruction_group; J=1-randrange(2)',
        primary_decode_seed=2026102691,secondary_decode_seed=2026207420,
        original8_labels_already_seen=True,exploratory_cost_ablation=True,independent_new8_unchanged=True,
        total_returned_token_limit=8192,absolute_sampling_seconds=510,publish_reserve_seconds=90,
        original_physical_CPU_memory_and_two_child_profiles_unchanged=True,first_head_cap=None,
        scoring_calls=0,unused_generated_heads=0,new_base_actor_trials=0,new_secondaryseed_guide_trials=5,
        original_primary_guides_reused=3,reused_rewards_not_new_prospective_outcomes=True,
        no_critic_or_same_pool_causal_gain_claim=True,automatic_retries=False,actor_launch_authorized=False)
    (SOURCE/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    shutil.copy2(Path(__file__),SOURCE/'scripts'/Path(__file__).name)
    shutil.copy2(ROOT/'scripts/queue_single_guide_preselected_q36_round29.py',SOURCE/'scripts/queue_single_guide_preselected_q36_round29.py')
    # Reuse the actual original native import/guide proof. No actor class change
    # or new native mechanics is introduced by a configured decode seed.
    sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
    from scripts.single_tail_fair_budget_support import validate_public_inputs,native_proof
    from harbor.models.trial.config import TrialConfig
    preflight=[]
    for item in newitems:
        cfg,task,inputs=validate_public_inputs(manifest,item)
        TrialConfig.model_validate(cfg)
        proof=native_proof(manifest,cfg)
        assert proof['ready']
        preflight.append(dict(task=item['task'],public_inputs=inputs,native_proof=proof,
            actual_TrialConfig_model_validated=True,actor_constructed=False))
    unchanged=[]
    for directory in('power_agent','research'):
        for path in sorted((OLD/directory).rglob('*.py')):
            relative=path.relative_to(OLD)
            if path.read_bytes()!=(SOURCE/relative).read_bytes():raise RuntimeError('Original actor policy source changed: '+str(relative))
            unchanged.append(str(relative))
    prepare=dict(at=utc(),passed=True,phase='prepared_no_actor_launch',source_snapshot=str(SOURCE),rows=rows,
        configuration_differences=diffs,actual_public_input_and_native_proof_preflight=preflight,
        original_policy_source_files_byte_equal=unchanged,original_guide_bytes_equal=manifest['original_guide_bytes_equal'],
        only_driver_source_changes=['SOURCE administrative frozen directory','prepare-mode constructor artifact directory'],
        fixed_original_tasks=8,new_actor_trials=5,reused_original_fullguides=3,new_base_actor_trials=0,
        source_labels_already_seen=True,actor_API_VM_calls=0,model_endpoint_readiness='Original Q36 fullguides completed on both same endpoints; no new network/model calls in preparation',
        launch_argv_after_root_review=['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python',str(SOURCE/'scripts/queue_single_guide_preselected_q36_round29.py'),'--launch'],
        boundary='Exploratory already-observed8 task cost ablation. No learned score, no new heldout confirmation, no same-realized-pool reward counterfactual.')
    PREPARED.write_text(json.dumps(prepare,indent=2)+'\n')
    print(json.dumps(dict(artifact=str(PREPARED),passed=True,new_actor_trials=5,reused=3,actor_API_VM_calls=0)))


if __name__=='__main__':main()
