"""Actual training-only pre-tool snapshot coverage; no fitted value/actor calls."""
import json
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent')
def main():
    rows=[json.loads(l)for l in(ROOT/'artifacts/paired_selection_training_20261012/features.jsonl').read_text().splitlines()]
    eligibility=json.loads((ROOT/'artifacts/paired_selection_training_manifest_20261012.json').read_text())
    reassessed={r.get('feature_id'):(r.get('posthoc_official_gate_reassessment')or{}).get('applied')is True for r in eligibility['rows']if r.get('features_exported')}
    records=[];observations=0
    for feature in rows:
        if feature['split']!='training':raise ValueError('No heldout telemetry audit')
        source=feature['source_directory']
        directory=Path(source);collection=json.loads((directory/'collection.json').read_text())
        assert collection['fit_allowed']is True or (feature['task']=='task_000003_2a1af405'and reassessed.get(feature['feature_id'])is True)
        for role,base in[(0,directory),(1,directory/'secondary')]:
            path=base/'agent/pre_tool_value_prefixes.jsonl';snapshots=[json.loads(l)for l in path.read_text().splitlines()]if path.exists()else[]
            boundary=[]
            for r in snapshots:
                count=sum(any(cmd['keystrokes'].strip()for cmd in t['commands'])for t in r['input_public_history'])
                assert count==r['boundary_meaningful_action_batches']and count in [0,4,8]
                assert r['branch_role']==role and r['common_head_barrier_committed']is True and r['hidden_verifier_read']is False
                state=r['returned_budget'];assert state['remaining']==state['limit']-state['used']
                assert state['limit']==collection['branch_resource_states'][role]['limit']
                assert r['original_absolute_deadline']==collection['common_absolute_deadline']
                assert abs(r['remaining_seconds']-max(0,r['original_absolute_deadline']-r['captured_monotonic']))<1e-8
                assert r['captured_monotonic']>=collection['head_barrier_monotonic']
                raw=r['current_raw_pre_tool_response'];assert raw['extra']['generation_status']=='complete'
                ids=raw['prompt_token_ids'];n=raw['extra']['context_budget']['continuation_prefix_tokens'];assert isinstance(n,int)and 0<=n<=len(ids)
                if count==0:
                    assert state==collection['branch_resource_states'][role]
                    assert raw==collection['head_records'][str(role)]['response']
                boundary.append(count);observations+=1
            assert len(boundary)==len(set(boundary))
            records.append(dict(feature_id=feature['feature_id'],model=feature['model'],stratum=feature['resource_stratum'],group=feature['public_instruction_group'],role=role,
                actual_recorded_boundaries=boundary,missing_fixed_boundaries=[b for b in[0,4,8]if b not in boundary],path=str(path)if path.exists()else None,
                source_directory=str(directory),snapshot_numeric_and_native_context_checks_passed=True,missing_not_backfilled=True))
    report=dict(passed=True,valid_training_pairs=len(rows),actual_pre_tool_records=observations,records=records,actor_calls=0,encoder_calls=0,VM_calls=0,
        private_branch_remaining_at4_8_not_falsely_called_common_midpoint_b=True,old_missing_records_not_synthesized=True,
        scope='Actual future-only immutable client pre-tool snapshots, without counterpart Q or deployment gain certification',heldout_sources_read=False)
    path=ROOT/'artifacts/paired_pre_tool_telemetry_coverage_round24_20261012.json';path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(report=str(path),passed=True,pairs=len(rows),records=observations)))
if __name__=='__main__':main()
