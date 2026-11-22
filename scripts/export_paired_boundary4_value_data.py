"""Export actual immutable branch-local pre-tool K4 snapshots, no fitting.

Labels are separate. Missing snapshots retain their fixed planned weights;
neither historical midpoint states nor common counterpart budgets are invented.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/cpfs01/pnx/power_agent')
OUT = ROOT/'artifacts/paired_boundary4_value_training_20261012'


def loadlines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    prior = ROOT/'artifacts/paired_selection_training_20261012'
    existing = loadlines(prior/'features.jsonl')
    labels = {row['feature_id']: row for row in loadlines(prior/'labels.jsonl')}
    eligibility = json.loads((ROOT/'artifacts/paired_selection_training_manifest_20261012.json').read_text())
    coverage = json.loads((ROOT/'artifacts/paired_pre_tool_telemetry_coverage_round24_20261012.json').read_text())
    assert coverage['passed'] and coverage['valid_training_pairs']==len(existing)
    audited = {(row['feature_id'], row['role']): row for row in coverage['records']}
    by_id = {row['feature_id']: row for row in existing}
    features_out = []; labels_out = []; planned = []
    for pair in eligibility['rows']:
        for role in [0, 1]:
            record = dict(model=pair['model'], resource_stratum=pair['stratum'],
                public_instruction_group=pair['group'], task=pair['task'], branch_role=role,
                planned_branch_weight=1/16, planned_task_weight=1/8,
                boundary_action_batches=4, status='missing_valid_pair', exported=False)
            planned.append(record)
            if not pair['features_exported']:
                record['pair_status'] = pair['status']
                continue
            feature_id = pair['feature_id']; base = by_id[feature_id]
            assert base['split']=='training' and labels[feature_id]['split']=='training'
            checked = audited[feature_id, role]
            assert checked['snapshot_numeric_and_native_context_checks_passed']
            if 4 not in checked['actual_recorded_boundaries']:
                record['status']='missing_actual_immutable_boundary4_snapshot'
                continue
            source = Path(base['source_directory'])
            collection = json.loads((source/'collection.json').read_text())
            ordinary_readiness_reassessment=(pair.get('posthoc_official_gate_reassessment')or{}).get('applied')is True
            assert (collection['status']=='completed_with_valid_head_pair' and collection['fit_allowed'] is True) or (
                base['task']=='task_000003_2a1af405'and ordinary_readiness_reassessment and
                collection['status']=='completed_without_valid_head_pair')
            branch = source if role==0 else source/'secondary'
            path = branch/'agent/pre_tool_value_prefixes.jsonl'
            rows = [r for r in loadlines(path) if r['boundary_meaningful_action_batches']==4]
            assert len(rows)==1
            r = rows[0]
            assert r['branch_role']==role and r['common_head_barrier_committed']
            assert not r['hidden_verifier_read'] and r['scorer_present'] is False
            count = sum(any(c['keystrokes'].strip() for c in t['commands']) for t in r['input_public_history'])
            assert count==4
            b = r['returned_budget']
            assert b['remaining']==b['limit']-b['used'] and b['used']>=0 and b['remaining']>=0
            assert b['limit']==collection['branch_resource_states'][role]['limit']
            assert r['original_absolute_deadline']==collection['common_absolute_deadline']
            assert abs(r['remaining_seconds']-max(0., r['original_absolute_deadline']-r['captured_monotonic']))<1e-8
            raw = r['current_raw_pre_tool_response']
            assert raw['extra']['generation_status']=='complete'
            n = raw['extra']['context_budget']['continuation_prefix_tokens']
            assert isinstance(n, int) and 0<=n<=len(raw['prompt_token_ids'])
            row_id = feature_id+'/boundary4/role'+str(role)
            # Literal allowlist: each string/history was written at the native
            # response hook before CURRENT tools; never read final public history.
            features_out.append(dict(feature_id=row_id, parent_pair_feature_id=feature_id,
                model=base['model'], resource_stratum=base['resource_stratum'],
                public_instruction_group=base['public_instruction_group'], task=base['task'],
                split='training', branch_role=role, planned_branch_weight=1/16,
                planned_task_weight=1/8, boundary_action_batches=4,
                publicroot=r['original_public_root_prompt'],
                actual_native_hook_input_prompt=r['actual_native_hook_input_prompt'],
                input_public_history=r['input_public_history'],
                public_chat_messages=r['public_chat_messages'],
                current_raw_response=raw,
                selection_time_resources={k:r[k] for k in ['captured_monotonic','returned_budget',
                    'original_absolute_deadline','remaining_seconds','controller_resources','local_exact_state']},
                source_snapshot_file=str(path), source_branch_directory=str(branch),
                boundary_rule=r['boundary_rule'],
                scope='Existing initial-head paired proposal; branch-local actual remaining tokens/time. Not a common-midpoint-budget state or solo deployment/promotion certificate.'))
            label = labels[feature_id]
            labels_out.append(dict(feature_id=row_id, parent_pair_feature_id=feature_id,
                model=base['model'], resource_stratum=base['resource_stratum'],
                public_instruction_group=base['public_instruction_group'], split='training',
                branch_role=role, planned_branch_weight=1/16,
                official_reward=label['primary_official_reward' if role==0 else 'secondary_official_reward'],
                actual_stop_reason=label['primary_actual_stop_reason' if role==0 else 'secondary_actual_stop_reason'],
                official_execution=label['official_execution']['primary' if role==0 else 'secondary'],
                use='Separate offline auxiliary continuation label under existing paired waiting/after-both-actors grading law; never a feature.'))
            record.update(status='actual_boundary4_exported', exported=True, feature_id=row_id,
                actual_branch_remaining_tokens=b['remaining'], source_snapshot_file=str(path))
    assert len(planned)==64
    OUT.mkdir(exist_ok=True)
    for name, rows in [('features.jsonl',features_out),('labels.jsonl',labels_out)]:
        (OUT/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    report = dict(at=datetime.now(timezone.utc).isoformat(), feature_file=str(OUT/'features.jsonl'),
        label_file=str(OUT/'labels.jsonl'), fixed_boundary=4, planned_branch_rows=64,
        exported_branch_rows=len(features_out), planned=planned,
        immutable_snapshot_source_only=True, current_response_tools_not_executed_at_capture=True,
        branch_role_paths_verified=True, missing_not_imputed=True, available_weights_not_renormalized=True,
        independent_model_and_resource_stratum_required=True,
        cross_validation_rule='Hold out whole public_instruction_group including both branches; fit separate model/resource stratum, never prefix-random split.',
        selection_and_survival_bias='Boundary4 exists only if historical branch reaches it under the initial-head paired collection. This is a conditional observed-prefix diagnostic; no censoring adjustment or full task coverage claim.',
        shared_midpoint_budget_claim=False, deployment_claim=False, heldout_read=False,
        model_calls=0, encoder_calls=0, VM_calls=0, fitted=False,
        eligibility_source=str(ROOT/'artifacts/paired_selection_training_manifest_20261012.json'),
        actual_snapshot_audit=str(ROOT/'artifacts/paired_pre_tool_telemetry_coverage_round24_20261012.json'))
    path=ROOT/'artifacts/paired_boundary4_value_training_manifest_20261012.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(manifest=str(path),planned=64,exported=len(features_out),model_calls=0)))


if __name__=='__main__':
    main()
