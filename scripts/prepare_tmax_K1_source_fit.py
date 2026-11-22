"""Freeze the approved one exploratory K1 source experiment before encoding."""
import copy
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from scripts.tmax_K1_source_public_renderer import HEADERS, native_sections

ROOT=Path('/cpfs01/pnx/power_agent')
INITIAL=ROOT/'artifacts/tmax_success_density_ratio_round27_20261012'
FEEDBACK=ROOT/'artifacts/tmax_first_action_feedback_plan_round27_20261012'
OUT=ROOT/'artifacts/tmax_K1_source_density_round27_20261012'


def main():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'protocol.json').exists(), 'Preserve the single frozen experiment'
    base=json.loads((INITIAL/'protocol.json').read_text())
    old=[json.loads(s)for s in (INITIAL/'public_first_head_features.jsonl').read_text().splitlines()]
    eligible={r['feature_id']:r for r in old}
    rows=[]
    for line in (FEEDBACK/'public_first_action_features_all.jsonl').open():
        r=json.loads(line)
        if r['feature_id'] not in eligible:continue
        previous=eligible[r['feature_id']]
        assert r['task']==previous['task'] and r['sections']['instruction']==previous['sections']['instruction']
        assert r['sections']['initial_head']==previous['sections']['initial_head']
        assert r['source_split']['split']==previous['split'] and r['source_split']['source_group']==previous['source_group']
        rows.append(dict(feature_id=r['feature_id'],task=r['task'],source_group=previous['source_group'],split=previous['split'],
                         original_reference_row=r['original_reference_row'],sections=r['sections'],causal_stage=r['causal_stage'],
                         no_future_observation_used=True,exact_resource_state=None))
    assert [r['feature_id']for r in rows]==[r['feature_id']for r in old] and len(rows)==6629
    assert sum(r['causal_stage']['first_action_complete_by_exact_call_ids']for r in rows)==6627
    assert sum(r['causal_stage']['first_action_not_executed_format_rejection']for r in rows)==2
    unique=len({json.dumps(r['sections'],sort_keys=True,ensure_ascii=False)for r in rows})
    assert unique==6509
    (OUT/'public_first_head_features.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n'for r in rows))
    # Identical original source lists/overlap/weights and group splits.
    shutil.copyfile(INITIAL/'source_labels_not_rewards.jsonl',OUT/'source_labels_not_rewards.jsonl')
    protocol=copy.deepcopy(base)
    protocol.update(at=datetime.now(timezone.utc).isoformat(),phase='frozen_before_one_K1_encoding_fit',
        parent_failed_initial_fit=str(INITIAL/'fit_manifest.json'),exploratory_source_validation_previously_seen=True,
        actor_calls=0,encoder_calls=0,model_fit=False,downloads=0,
        target='log q_author_success(first-response-feedback state|task)/p_all(first-response-feedback state|task), not reward/current Q',
        interpretation='Source validation reused after initial-head failure; exploratory screening, not an independent confirmation or deployment gain.',
        authorization='Root approved one frozen4B encoding and one original fixed source-NCE fit, GPU1 existing service unchanged, no actors or service deployment.',
        actual_unique_inputs=unique,
        source_weight_split_and_head_parity=dict(rows=6629,head_text_exactly_unchanged=True,instruction_exactly_unchanged=True,
                    source_labels_exactly_copied=True,source_groups_unchanged=True,source_training_groups=909,source_validation_groups=227),
        prospective_screening_gate=dict(distinguishable_validation_tasks=52,condition='macro source AUC >.5',
                    passing_not_official_or_independent_gain=True,no_sign_flip_refit_or_search=True),
        service_changed=False,source_potential_online_deployment_authorized=False)
    protocol['files'].update(features=str(OUT/'public_first_head_features.jsonl'),weak_source_labels=str(OUT/'source_labels_not_rewards.jsonl'))
    protocol['rendering']=dict(boundary='First attempted response and all immediately corresponding execution feedback or explicit harness format rejection, before any next assistant.',
        allowlist=['original public instruction','initial_head.reasoning_content/content/actual named tool calls','first_action_feedback actual content and original call-index association'],
        forbidden=['source labels','task/run/trial/model IDs in text','later assistant/tools','official/final result','invented remainingtime/budget'],
        segment_token_caps=dict(instruction=2048,initial_head=4096,first_action_feedback=2048),total_token_cap=8192,
        truncation='Original instruction/head caps retained; append feedback, then wholeinput token-prefix cap8192 inclusiveheaders. Record both segment and global truncation per input.',
        headers=HEADERS, teacher_tool='persistent bash actual tool-call ID matching',native_tool='actual tmux/terminal_keystrokes batch observation, not relabeled bash or per-command outputs')
    protocol['estimated_resources'].update(expected_walltime='Measure actual GPU time; earlier6492-head encoding385sec, newfeedback length increases attention cost.',
                            monetary_cost='0 model API calls; local GPU cost real, USD unknown.')
    # Check existing actual native K1 schema without consulting outcome labels.
    native_protocol=json.loads((ROOT/'artifacts/public_K1_semantic_Q_round26_20261012/protocol.json').read_text())
    native=json.loads(Path(native_protocol['feature_source']).open().readline())
    turn=native['public_first_turn']
    assert set(('commands','observation','pending_completion_after','terminal','timeout_occurred'))<=set(turn)
    # Construct an administrative raw JSON response from the recorded commands
    # solely to check schema; not claimed to be the real saved raw response.
    raw=dict(content=json.dumps(dict(analysis='',plan='',commands=turn['commands'])),reasoning_content='')
    example=native_sections('administrative schema-only example',raw,turn)
    actual=json.loads(example['first_action_feedback'])[0]
    assert actual['content']==turn['observation'] and actual['observed_command_batch']==turn['commands']
    schema=dict(frozen_at=protocol['at'],actual_native_source=native_protocol['feature_source'],
        actual_first_turn_fields=sorted(turn), observation_field='public_first_turn.observation',
        schema_only_constructed_raw_response_not_real_model_response=True,
        no_reward_field_read=True,native_batch_aggregation_preserved=True,
        pending_completion_and_terminal_and_timeout_actual_public_fields=True,
        no_rename_to_teacher_bash=True,teacher_nonexecuted_rejections=2,
        approved_caps=protocol['rendering']['segment_token_caps'],totalcap=8192,
        current_service_unchanged=True,actor_calls=0,encoder_calls=0,fit_calls=0)
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False)+'\n')
    (OUT/'renderer_schema_before_fit.json').write_text(json.dumps(schema,indent=2)+'\n')
    freeze=OUT/'frozen_encoding_fit_source';freeze.mkdir(exist_ok=True)
    for name in ['tmax_K1_source_public_renderer.py','prepare_tmax_K1_source_fit.py','encode_tmax_K1_source_density.py',
                 'fit_tmax_K1_source_density.py','queue_tmax_K1_source_density_fit.py','fit_tmax_success_density_ratio.py']:
        shutil.copyfile(ROOT/'scripts'/name,freeze/name)
    shutil.copyfile(OUT/'protocol.json',freeze/'protocol.json')
    print(json.dumps(dict(protocol=str(OUT/'protocol.json'),unique_inputs=unique,rows=len(rows),schema_native_source=schema['actual_native_source'])))


if __name__=='__main__':main()
