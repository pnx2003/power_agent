"""Offline pre-tool features and separate official labels, fixed training groups.

No future observations, final controller state or verifier output enter features.
No selector is fitted, and no heldout task directory/label is opened.
"""
import json
from datetime import datetime,timezone
from pathlib import Path
from scripts.paired_external_collection_support import ROOT,INITIAL_HEAD_PROTOCOL,LOW_RESOURCE_INITIAL_HEAD_PROTOCOL
from scripts.audit_paired_initial_external_pilots import audit
from scripts.audit_paired_guide_collection import native_prefix

OUT=ROOT/'artifacts/paired_selection_training_20261012'

def export():
    OUT.mkdir(exist_ok=True)
    features=[];labels=[];planned=[];seen=set()
    for stratum,protocol_path,dirname in [
        ('L131072',INITIAL_HEAD_PROTOCOL,'paired_external_collection_20261011'),
        ('L8192',LOW_RESOURCE_INITIAL_HEAD_PROTOCOL,'paired_external_collection_L8192_20261012')]:
        protocol=json.loads(protocol_path.read_text())
        # Metadata-only rows establish eligibility; never open heldout sources.
        rows={r['public_instruction_group']:r for r in protocol['rows'] if r['split']=='training'}
        if len(rows)!=8:raise RuntimeError('Expected eight independent fixed training groups')
        for group,row in rows.items():
            for model in ['Qwen/Qwen3.6-35B-A3B','Qwen/Qwen3.5-35B-A3B']:
                planned.append(dict(stratum=stratum,group=group,task=row['task'],model=model,
                    planned_task_weight=1/8,status='not_completed',features_exported=False))
        target={(p['group'],p['model']):p for p in planned if p['stratum']==stratum}
        for directory in sorted((ROOT/'artifacts'/dirname).glob('tmax-*-initial-head-*-training-pilot-20261011')):
            path=directory/'collection.json'
            if not path.exists():continue
            data=json.loads(path.read_text())
            if data.get('source_protocol')!=str(protocol_path) or data.get('task_split')!='training':continue
            roles=data.get('candidate_seed_roles')or[]
            if not roles:continue
            key=(data.get('public_instruction_group'),roles[0]['model'])
            if key not in target:continue
            unique=(stratum,*key)
            if unique in seen:raise RuntimeError('Duplicate actual pair for fixed task/prior/stratum; never select by label')
            seen.add(unique);row=target[key]
            row.update(status=data['status'],directory=str(directory),
                aggregate_returned_tokens=data.get('aggregate_returned_tokens'),
                head_barrier_status=data.get('head_barrier_status'))
            if data['status']not in ['completed_with_valid_head_pair','completed_without_valid_head_pair']:
                row['exclusion_reason']='Unfinished or pair gate/fit permission not valid; missing is not reward0'
                continue
            try:checked=audit(directory)
            except (KeyError,ValueError,OSError,TypeError,IndexError) as error:
                row['exclusion_reason']='Actual offline audit exception: '+type(error).__name__+': '+str(error)
                continue
            if checked['all_checks_passed']is not True:
                row['exclusion_reason']='Actual independent readback gate failed'
                row['failed_checks']=[k for k,v in checked['checks'].items()if not v]
                continue
            narrow_reassessment=(data.get('fit_allowed')is not True and
                data.get('protocol_group_fit_permission')is True and
                rows[key[0]]['task']=='task_000003_2a1af405' and
                all((e.get('ordinary_task_setup_assertion_evidence')or{}).get('completed_task_readiness_setup_assertions')==4
                    for e in checked['official_execution'].values()))
            if data.get('fit_allowed')is not True and not narrow_reassessment:
                row['exclusion_reason']='Original fit gate false without the specific documented task-readiness assertion correction'
                continue
            row['posthoc_official_gate_reassessment']=dict(applied=narrow_reassessment,
                original_collection_status=data['status'],original_collection_fit_allowed=data.get('fit_allowed'),
                scope='Only completed task_000003_2a1af405 missing actor readiness signal; raw rewards, costs and original collection files unchanged')
            prefix=json.loads(Path(data['public_prefix_path']).read_text())
            if data['collection_capture_batches']!=0 or prefix['turns']!=[]:raise RuntimeError('This exporter only supports fixed initial checkpoint')
            heads=[data['head_records'][str(i)]for i in [0,1]]
            context=[native_prefix(h['response'])for h in heads]
            if context[0]is None or context[0]!=context[1]:raise RuntimeError('Explicit actual client context IDs missing/mismatched')
            # input_prompt is recorded when this native sample was requested;
            # sample observation/terminal_output are POST-tool and excluded.
            events=[json.loads(line)for line in (directory/'agent/cumulative_mcmc_events.jsonl').read_text().splitlines()]
            sample=next(e for e in events if e.get('event')=='sample'
                and e.get('response')==heads[0]['response']['content']
                and e.get('completion_token_ids')==heads[0]['response']['completion_token_ids']
                and e.get('context_budget')==heads[0]['response']['extra']['context_budget'])
            public_row=rows[key[0]]
            instruction=(Path(public_row['task_path'])/'instruction.md').read_text()
            feature_id=f'{stratum}/group{key[0]}/{key[1]}'
            exported_heads=[]
            for role,h in enumerate(heads):
                r=h['response'];extra=r.get('extra')or{}
                exported_heads.append(dict(role=role,paid_returned_tokens=h['cost'],
                    captured_monotonic=h['captured_monotonic'],
                    raw_response={k:r.get(k)for k in ['content','reasoning_content','model_name','prompt_token_ids','completion_token_ids','usage']},
                    pre_tool_response_metadata={k:extra.get(k)for k in ['finish_reason','generation_status','context_budget']}))
            resources={k:data.get(k)for k in [
                'prefix_used_tokens','original_token_limit','head_cap','scorer_returned_tokens','scorer_present',
                'common_remaining_tokens','common_remaining_seconds','branch_resource_states','common_absolute_deadline',
                'original_deadline','capture_monotonic','head_barrier_monotonic','fork_setup_seconds',
                'primary_resources','secondary_resources',
                'head_barrier_enforced_branch_profiles','head_barrier_controller_resources','head_barrier_resource_snapshot_monotonic',
                'primary_prefix_controller_resources','secondary_prefix_controller_resources','prefix_controller_resources_equal']}
            resources['snapshot_provenance']=dict(
                branch_resource_states='Literal scalar snapshot made once when both heads commit; not later returned-budget objects',
                primary_and_secondary_resources='Actual common checkpoint HostConfig snapshots before head generation',
                prefix_controller_resources='Common checkpoint controller snapshots before heads, not barrier-time counters; absent old records remain null',
                head_barrier_controller_snapshot_present=data.get('head_barrier_controller_resources')is not None,
                head_barrier_profile_snapshot_present=data.get('head_barrier_enforced_branch_profiles')is not None,
                aggregate_enforced_branch_profiles_excluded='Mutable inspection append-list is not exported as a barrier snapshot; no retrospective timestamp inferred',
                final_controller_resources_used=False)
            features.append(dict(feature_id=feature_id,model=key[1],resource_stratum=stratum,
                public_instruction_group=key[0],task=public_row['task'],split='training',planned_task_weight=1/8,
                task_instruction=instruction,public_initial_prefix=prefix,
                common_actual_client_request_token_ids=context[0],
                primary_recorded_pre_tool_input_prompt=sample['input_prompt'],
                input_prompt_note='Native request string for the matching completed response; may include already-generated partial head tokens. Common base context is separately recorded as explicit stripped client token IDs.',
                heads=exported_heads,selection_time_resources=resources,
                candidate_seed_roles=roles,candidate_law=data.get('candidate_law'),target_law=data.get('target_law'),
                candidate_exchangeability_established=data.get('candidate_exchangeability_established'),
                source_directory=str(directory),
                features_boundary='After both raw heads and paid costs, before executing either head tool action; no tail/public observations/final counters/verifier/label fields'))
            labels.append(dict(feature_id=feature_id,model=key[1],resource_stratum=stratum,
                public_instruction_group=key[0],split='training',planned_task_weight=1/8,
                primary_official_reward=checked['labels'][0],secondary_official_reward=checked['labels'][1],
                paired_outcome_T=checked['paired_outcome_T'],official_execution=checked['official_execution'],
                aggregate_paid_returned_tokens=checked['aggregate_paid_returned_tokens'],
                aggregate_input_tokens=checked['aggregate_input_tokens'],aggregate_cache_tokens=checked['aggregate_cache_tokens'],
                primary_actual_stop_reason=data.get('primary_stop_reason'),secondary_actual_stop_reason=data.get('secondary_stop_reason'),
                use='Offline training labels only; never a selection-time input or current deployment gain certificate'))
            row.update(features_exported=True,feature_id=feature_id,actual_audit_all_checks_passed=True,
                label_target_T=checked['paired_outcome_T'])
    for filename,values in [('features.jsonl',features),('labels.jsonl',labels)]:
        (OUT/filename).write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n'for v in values))
    summaries=[]
    for stratum in ['L131072','L8192']:
        for model in ['Qwen/Qwen3.6-35B-A3B','Qwen/Qwen3.5-35B-A3B']:
            items=[r for r in labels if r['resource_stratum']==stratum and r['model']==model]
            summaries.append(dict(stratum=stratum,model=model,planned_independent_task_groups=8,
                exported_valid_pairs=len(items),nonzero_pair_targets=sum(r['paired_outcome_T']!=0 for r in items),
                tie_pairs=sum(r['paired_outcome_T']==0 for r in items),
                paired_ranking_fit_ready=False,fit_readiness_reason='No fitting authorized by this exporter; nonzero labels and independent group coverage must be reviewed separately'))
    report=dict(at=datetime.now(timezone.utc).isoformat(),feature_file=str(OUT/'features.jsonl'),label_file=str(OUT/'labels.jsonl'),
        rows=planned,model_stratum_summaries=summaries,actor_calls=0,new_VM_calls=0,scorer_fitted=False,
        heldout_sources_opened=False,heldout_labels_read=False,models_or_strata_pooled=False,
        task_weight_rule='Each original task group has fixed weight1/8 within its own model and resource stratum. A task is never multiplied into independent groups by two models/two branches/two strata.',
        scope='Full paid two-tail training collection; conditional native queue/time law, not a one-tail deployment or L131072 performance certificate')
    path=ROOT/'artifacts/paired_selection_training_manifest_20261012.json';path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(manifest=str(path),summaries=summaries)))

if __name__=='__main__':export()
