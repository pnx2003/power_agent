"""Freeze original Q35 controls + exact R33 judge/acceptance method; no actor."""
import copy
from datetime import datetime, timezone
import difflib
import json
from pathlib import Path
import shutil

ROOT = Path('/cpfs01/pnx/power_agent')
PREVIOUS = ROOT / 'artifacts/online_pair_judge_late_preaction_source_round33_20261012'
ORIGINAL = ROOT / 'artifacts/single_tail_fair_budget_source_round26_20261012'
TRANSPORT = ROOT / 'artifacts/single_tail_Q35_transport_once_source_round27_20261012'
SOURCE = ROOT / 'artifacts/online_pair_judge_Q35_source_round35_20261012'
CONFIGS = ROOT / 'artifacts/online_pair_judge_Q35_configs_round35_20261012'
TRIALS = ROOT / 'artifacts/online_pair_judge_Q35_trials_round35_20261012'


def main():
    if SOURCE.exists() or CONFIGS.exists(): raise RuntimeError('Preserve fixed once Q35 preparation')
    registration_path = ROOT / 'artifacts/online_pair_judge_Q35_transport_registration_round35_20261012.json'
    registration = json.loads(registration_path.read_text())
    assert registration['selection_seed_master'] == 2026103501
    original = json.loads((ORIGINAL / 'driver-manifest.json').read_text())
    rows = sorted((r for r in original['trials'] if r['arm'] == 'full_guide' and r['split'] == 'heldout'), key=lambda r:r['public_instruction_group'])
    assert [r['task'] for r in rows] == registration['fixed_all8']
    metadata = json.loads((ROOT / 'artifacts/current_endpoint_model_metadata_readback_round34_20261012.json').read_text())
    model = next(r for r in metadata['rows'] if r['host'] == '109.22.128.161')
    assert model['status'] == 200 and model['model_info']['model_path'] == '/cpfs01/models/Qwen/Qwen3.5-35B-A3B'
    assert model['model_info']['tokenizer_path'] == model['model_info']['model_path']
    backend = [p for folder in ('power_agent','research') for p in (ORIGINAL/folder).rglob('*.py')]
    assert len(backend) == 77 and all(p.read_bytes() == (PREVIOUS/p.relative_to(ORIGINAL)).read_bytes() for p in backend)
    assert (ORIGINAL/'data/compiled_experiences.json').read_bytes() == (PREVIOUS/'data/compiled_experiences.json').read_bytes()
    shutil.copytree(PREVIOUS, SOURCE, ignore=shutil.ignore_patterns('__pycache__','*.log'))
    for name in ('single_tail_fair_budget_support.py', 'single_tail_transport_once_adapter.py'):
        shutil.copyfile(TRANSPORT/'scripts'/name, SOURCE/'scripts'/name)
    shutil.copyfile(registration_path, SOURCE/'Q35_frozen_registration.json')
    # Administrative namespace only; actor and native acceptance code is unchanged.
    replacements = dict(
        run_online_pair_judge_Q35_trial_round35='run_online_pair_judge_late_preaction_trial_round33',
        queue_online_pair_judge_Q35_fixed8_round35='queue_online_pair_judge_fixed8_round33',
        probe_online_pair_judge_Q35_wire_round35='probe_online_pair_judge_wire_round32')
    for new_name, old_name in replacements.items():
        before = (ROOT/'scripts'/(old_name+'.py')).read_text()
        after = before.replace("SOURCE = ROOT / 'artifacts/online_pair_judge_late_preaction_source_round33_20261012'", "SOURCE = ROOT / 'artifacts/online_pair_judge_Q35_source_round35_20261012'")
        after = after.replace("SOURCE=ROOT/'artifacts/online_pair_judge_late_preaction_source_round33_20261012'", "SOURCE=ROOT/'artifacts/online_pair_judge_Q35_source_round35_20261012'")
        after = after.replace("SOURCE=ROOT/'artifacts/online_pair_judge_late_preaction_source_round32_20261012'", "SOURCE=ROOT/'artifacts/online_pair_judge_Q35_source_round35_20261012'")
        after = after.replace('online_pair_judge_fixed8_owned_queue_round33_20261012.json', 'online_pair_judge_Q35_fixed8_owned_queue_round35_20261012.json')
        after = after.replace('scripts.run_online_pair_judge_late_preaction_trial_round33', 'scripts.run_online_pair_judge_Q35_trial_round35')
        after = after.replace('from power_agent.online_pair_judge_late_preaction_round32 import', 'from power_agent.online_pair_judge_late_preaction_round33 import')
        after = after.replace('from scripts.late_preaction_fair_support_round31 import native_proof,validate_public_inputs', 'from scripts.online_pair_judge_support_round33 import native_proof,validate_public_inputs')
        after = after.replace('Original frozen Q36 guide/backend', 'Original frozen Q35 guide/backend')
        after = after.replace('online-pair-judge-tiny-wire-round32-20261012', 'online-pair-judge-Q35-tiny-wire-round35-20261012')
        if new_name.startswith('probe_'):
            after = after.replace("        result=await actor._judge_pair(payload)", """        wire_observation={}
        async def response_model_hook(response):
            await response.aread()
            data=response.json()
            wire_observation['response_model']=data.get('model')if isinstance(data,dict)else None
        actor._llm._client.event_hooks.setdefault('response',[]).append(response_model_hook)
        record['requested_model_alias']=actor._llm.model_name.removeprefix('openai/')
        result=await actor._judge_pair(payload)
        record.update(wire_observation)""")
        path = ROOT/'scripts'/(new_name+'.py'); path.write_text(after)
        (SOURCE/'scripts'/(new_name+'.py')).write_text(after)
        (SOURCE/(new_name+'_namespace_diff.txt')).write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile=old_name,tofile=new_name)))
    CONFIGS.mkdir(); new_rows=[]; baseline=[]
    for row in rows:
        before = json.loads(Path(row['configuration']).read_text()); after = copy.deepcopy(before)
        group=row['public_instruction_group']; name=f"online-pair-judge-late-{row['task']}-q35-round35-20261012"
        kwargs=after['agent']['kwargs']
        assert kwargs['sampling_seed'] == 2026102691 and kwargs['total_token_limit'] == 8192
        assert kwargs['llm_kwargs']['tokenizer_path'] == model['model_info']['tokenizer_path']
        assert kwargs['api_base'] == 'http://109.22.128.161:18600/v1'
        for key in ('selector_mode','protocol_seconds','scorer_token_reserve','selection_seed'): kwargs.pop(key,None)
        kwargs.update(experience_index_path=str(SOURCE/'data/compiled_experiences.json'), action_proposal_tokens=2048,
            action_proposal_timeout_sec=60., action_score_timeout_sec=30., mh_finishing_reserve_tokens=1024,
            mh_timeout_retries=0, pair_judge_presentation_seed=2026103202+104729*group,
            pair_judge_selection_seed=2026103501+104729*group)
        after.update(trial_name=name,trials_dir=str(TRIALS))
        after['agent'].update(name='online-pair-judge-late-preaction-mh-independent-acceptance',
            import_path='power_agent.online_pair_judge_late_preaction_round33:OnlinePairJudgeLatePreAction')
        path=CONFIGS/(name+'.json');path.write_text(json.dumps(after,indent=2)+'\n')
        original_outcome=Path(before['trials_dir'])/before['trial_name']/'single-tail-outcome.json'
        actual=json.loads(original_outcome.read_text())
        reward=actual.get('effective_official_reward')
        baseline.append(dict(task=row['task'],trial_name=before['trial_name'],outcome=str(original_outcome),
            effective_official_reward=reward,raw_reward=actual.get('raw_reward'),official_execution=actual.get('official_execution'),
            classification=actual.get('outcome_classification'),unknown_remains_null=reward is None))
        new_rows.append(dict(copy.deepcopy(row),name=name,configuration=str(path),arm='online_pair_judge_late_preaction_once',
            endpoint=kwargs['api_base'],reserved_slots=1,task_weight=.125,fit_allowed=False,
            public_task_input_snapshot=str(SOURCE/'task_public_inputs'/row['task']),
            original_base_configuration=row['configuration'],original_base_trial=before['trial_name'],original_base_outcome=str(original_outcome),
            acceptance_selection_seed=kwargs['pair_judge_selection_seed'],pair_judge_presentation_seed=kwargs['pair_judge_presentation_seed'],
            labels_already_seen_exploratory=True,pilot_scope='Q35_replication_existing_old8_not_fresh_holdout'))
    assert sum(r['effective_official_reward'] is not None for r in baseline) == 7
    assert [r['task'] for r in baseline if r['effective_official_reward'] is None] == ['task_000005_162ed362']
    prior=json.loads((PREVIOUS/'driver-manifest.json').read_text())
    manifest=dict(prior,at=datetime.now(timezone.utc).isoformat(),source_snapshot=str(SOURCE),trials=new_rows,
        original_Q35_source_snapshot=str(ORIGINAL), original_Q36_source_snapshot=str(ORIGINAL),
        legacy_native_proof_source_field_scope='Legacy key original_Q36_source_snapshot aliases actual original Q35 byteequal77 source solely for inherited source gate.',
        frozen_guide=str(SOURCE/'data/compiled_experiences.json'),registration=str(SOURCE/'Q35_frozen_registration.json'),
        root_registration=str(registration_path),acceptance_selection_seed_rule='2026103501+104729*original_public_instruction_group',
        required_tiny_wire_canary=str(ROOT/'artifacts/online_pair_judge_Q35_tiny_wire_round35_20261012.json'),
        actual_Q35_tiny_wire_pending=True,endpoint_model_metadata=str(ROOT/'artifacts/current_endpoint_model_metadata_readback_round34_20261012.json'),
        actual_served_weights_model_path=model['model_info']['model_path'],actual_served_tokenizer_path=model['model_info']['tokenizer_path'],
        request_alias_acceptance_not_assumed_from_GET_modelinfo=True, original_Q35_baseline_readback=baseline,
        original_baseline_valid_tasks=7,original_baseline_unknown_tasks=1,unknown_baseline_task='task_000005_162ed362',
        comparison_scope='All8 fixed denominator plus valid paired common subset; unknown baseline is null, not0. No baseline rerun or task filtering.',
        premodel_transport_source=str(TRANSPORT),premodel_upload_retry_scope='Only saved exact SSL UNEXPECTED_EOF once; original archive/TLS/source preserved; no model retry.',
        outcome_filename='single-tail-outcome.json',actor_launch_authorized=False,baseline_reruns=0,
        planned_queue_module='scripts.queue_online_pair_judge_Q35_fixed8_round35',
        planned_wire_module='scripts.probe_online_pair_judge_Q35_wire_round35')
    (SOURCE/'driver-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    report=dict(phase='prepared_no_actor_or_wire_called',manifest=str(SOURCE/'driver-manifest.json'),configs=8,
        original77_backend_bytes_equal=True,exact_R33_judge_and_acceptance_source_equal=True,original_guide_bytes_equal=True,
        baseline_valid=7,baseline_unknown=1,baseline_reruns=0,root_registration_bytes_preserved=True,
        source_scope='Exact R33 numerical method with original Q35 actor/tokenizer/backend plus already-approved premodel transport adapter.',
        API_VM_GPU_actor_calls=0)
    (SOURCE/'Q35_preparation_readback.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__': main()
