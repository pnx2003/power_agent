"""Freeze eight already-seen Q36 tasks for a prospective one-chat pair judge."""
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
from harbor.models.trial.config import TrialConfig
from scripts.prepare_shared_prefix_late_preaction_fixed8_round31 import differences

ROOT=Path('/cpfs01/pnx/power_agent')
ORIGINAL=ROOT/'artifacts/single_tail_q36_source_round26_20261012'
NATIVE=ROOT/'artifacts/shared_prefix_late_preaction_source_fixedclock_v2_round31_20261012'
SOURCE=ROOT/'artifacts/online_pair_judge_late_preaction_source_round32_20261012'
CONFIGS=ROOT/'artifacts/online_pair_judge_late_preaction_configs_round32_20261012'
TRIALS=ROOT/'artifacts/online_pair_judge_late_preaction_trials_round32_20261012'


def main():
    if SOURCE.exists()or CONFIGS.exists():raise RuntimeError('Preserve fixed once source/config namespace')
    shutil.copytree(NATIVE,SOURCE,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    added=['power_agent/online_pair_judge_late_preaction_round32.py',
        'scripts/late_preaction_fair_support_round31.py',
        'scripts/run_online_pair_judge_late_preaction_trial_round32.py',
        'scripts/probe_online_pair_judge_wire_round32.py',
        'scripts/verify_online_pair_judge_late_preaction_round32.py',
        'scripts/verify_shared_prefix_late_preaction_round31.py',
        'scripts/prepare_online_pair_judge_fixed8_round32.py',
        'scripts/prepare_shared_prefix_late_preaction_fixed8_round31.py']
    for name in added:shutil.copyfile(ROOT/name,SOURCE/name)
    CONFIGS.mkdir()
    originals=sorted([r for r in json.loads((ORIGINAL/'driver-manifest.json').read_text())['trials']
        if r['name'].startswith('single-tail-heldout-')and r['arm']=='full_guide'],
        key=lambda row:row['public_instruction_group'])
    assert len(originals)==8
    rows=[]
    for original in originals:
        before=json.loads(Path(original['configuration']).read_text());after=copy.deepcopy(before)
        group=original['public_instruction_group'];name=f"online-pair-judge-late-{original['task']}-q36-round32-20261012"
        after.update(trial_name=name,trials_dir=str(TRIALS))
        after['agent'].update(name='online-pair-judge-late-preaction-mh',
            import_path='power_agent.online_pair_judge_late_preaction_round32:OnlinePairJudgeLatePreAction')
        kwargs=after['agent']['kwargs']
        for key in ('selector_mode','protocol_seconds','scorer_token_reserve','selection_seed'):kwargs.pop(key,None)
        kwargs.update(experience_index_path=str(SOURCE/'data/compiled_experiences.json'),
            action_proposal_tokens=2048,action_proposal_timeout_sec=60.,action_score_timeout_sec=30.,
            mh_finishing_reserve_tokens=1024,mh_timeout_retries=0,
            pair_judge_presentation_seed=2026103202+104729*group)
        assert kwargs['sampling_seed']==2026102691 and kwargs['total_token_limit']==8192
        assert kwargs['api_base']==f"http://109.22.128.{153 if group%2==0 else 157}:18600/v1"
        TrialConfig.model_validate(after)
        path=CONFIGS/(name+'.json');path.write_text(json.dumps(after,indent=2)+'\n')
        row=dict(copy.deepcopy(original),name=name,arm='online_pair_judge_late_preaction_once',
            configuration=str(path),reserved_slots=1,task_weight=.125,
            pilot_scope='already_seen_old8_exploratory_not_fresh_holdout',
            labels_already_seen_exploratory=True,original_base_configuration=original['configuration'],
            original_base_trial=original['name'],configuration_differences=differences(before,after),
            pair_judge_presentation_seed=kwargs['pair_judge_presentation_seed'])
        row['public_task_input_snapshot']=str(SOURCE/'task_public_inputs'/row['task'])
        rows.append(row)
    manifest=dict(at=datetime.now(timezone.utc).isoformat(),source_snapshot=str(SOURCE),
        original_Q36_source_snapshot=str(ORIGINAL),native_source_snapshot=str(NATIVE),
        required_native_canary=str(ROOT/'artifacts/round31_shared_prefix_late_preaction_native_c19_fixedclock_20261012/report.json'),
        required_tiny_wire_canary=str(ROOT/'artifacts/online_pair_judge_tiny_wire_round32_20261012.json'),
        frozen_guide=str(SOURCE/'data/compiled_experiences.json'),trials=rows,
        presentation_seed_rule='2026103202 + 104729 * public_instruction_group; independent of actor/acceptance RNG; chosen before any judge call',
        judge=dict(endpoint_suffix='/v1/chat/completions',current_actor_model=True,max_tokens=256,
            temperature=0,enable_thinking=False,logprobs=False,token_ids_APIs=False,
            request_count_max=1,strict_output={'winner':'A or B'},score_assignment='winning original index1, losing0',
            judgment_context='Instruction, actual preceding3 publicnative interactions, two unexecuted actions, exact frozen continuationguide/controller and common conservative remaining resources'),
        before_primary_domain='max(0,min(2048,(remaining-returned-1024-256)//2,optionalcredit-256))',
        proposal_seconds=60,judge_seconds=30,kappa=1,total_returned_limit=8192,
        actual_judge_completion_charged_once=True,missing_judge_usage_conservatively_charges256_but_actual_fee_unknown=True,
        early_terminal_or_outside_domain_protected=True,unknown_invalid_partial_judge_preserves_primary=True,
        judge_retry=False,native_environment_or_clock_hooks_changed=False,
        one_serial_model_request_per_driver=True,physical_child_profiles=2,
        labels_already_seen_exploratory=True,new_base_actor_trials=0,
        future_independent_next8_unchanged=True,actor_launch_authorized=False,
        mathematical_scope='Pair-dependent preference acceptance. No single-action potential, detailed-balance target or full-budget gain certified; pair correctness/commonresource assumptions required.')
    (SOURCE/'driver-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    backend=[p for folder in('power_agent','research')for p in(ORIGINAL/folder).rglob('*.py')]
    original_equal=len(backend)==77 and all(p.read_bytes()==(SOURCE/p.relative_to(ORIGINAL)).read_bytes()for p in backend)
    native_equal=(SOURCE/'power_agent/shared_prefix_late_preaction_mh.py').read_bytes()==(NATIVE/'power_agent/shared_prefix_late_preaction_mh.py').read_bytes()
    guide_equal=(SOURCE/'data/compiled_experiences.json').read_bytes()==(ORIGINAL/'data/compiled_experiences.json').read_bytes()
    assert original_equal and native_equal and guide_equal
    report=dict(at=datetime.now(timezone.utc).isoformat(),phase='prepared_not_launched',
        manifest=str(SOURCE/'driver-manifest.json'),source_snapshot=str(SOURCE),configs=8,
        original77_backends_byte_equal=original_equal,passed_native_adapter_byte_equal=native_equal,
        original_frozen_guide_byte_equal=guide_equal,native_hooks_unchanged=True,
        actual_offline_fixture=str(ROOT/'artifacts/online_pair_judge_late_preaction_offline_review_round32_20261012.json'),
        actual_wire_canary_pending=True,model_API_GPU_VM_actor_launches=0,
        shared_endpoint_slots_per_driver=1,maximum_per_endpoint=4,rows=rows)
    path=ROOT/'artifacts/online_pair_judge_fixed8_preparation_round32_20261012.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(artifact=str(path),configs=8,original77_equal=True,native_hooks_equal=True,launches=0)))


if __name__=='__main__':main()
