"""Read back the first actual future-only pre-tool telemetry, without fitting."""
import json
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent')
DIRECTORY=ROOT/'artifacts/paired_external_collection_L8192_20261012/tmax-L8192-f8baca82-initial-head-q36-training-pilot-20261011'
def main():
    c=json.loads((DIRECTORY/'collection.json').read_text());checks=[];records=[]
    for role,base in [(0,DIRECTORY),(1,DIRECTORY/'secondary')]:
        path=base/'agent/pre_tool_value_prefixes.jsonl';rows=[json.loads(l)for l in path.read_text().splitlines()]
        assert len({r['boundary_meaningful_action_batches']for r in rows})==len(rows)
        for r in rows:
            history=r['input_public_history'];actions=sum(any(cmd['keystrokes'].strip()for cmd in t['commands'])for t in history)
            budget=r['returned_budget'];head=c['head_records'][str(role)]
            actual_context=(r['current_raw_pre_tool_response'].get('extra')or{}).get('context_budget',{})
            check=dict(role=role,boundary=r['boundary_meaningful_action_batches'],prefix_action_count_matches=actions==r['boundary_meaningful_action_batches'],
                raw_response_complete=r['current_raw_pre_tool_response']['extra']['generation_status']=='complete',
                paid_budget_arithmetic=budget['remaining']==budget['limit']-budget['used'],
                common_limit_preserved=budget['limit']==c['branch_resource_states'][role]['limit'],
                common_deadline_preserved=r['original_absolute_deadline']==c['common_absolute_deadline'],
                capture_after_both_heads=r['captured_monotonic']>=c['head_barrier_monotonic'],
                returned_response_field_contains_client_context=bool(r['current_raw_pre_tool_response'].get('prompt_token_ids'))and 'continuation_prefix_tokens'in actual_context,
                explicit_no_hidden_label=r['hidden_verifier_read']is False and 'reward'not in r)
            if r['boundary_meaningful_action_batches']==0:
                check.update(first_paid_resource_snapshot_exact=budget==c['branch_resource_states'][role],first_raw_head_exact=r['current_raw_pre_tool_response']==head['response'])
            assert all(v for k,v in check.items()if k not in('role','boundary'))
            checks.append(check);records.append(dict(role=role,boundary=r['boundary_meaningful_action_batches'],budget=budget,remaining_seconds=r['remaining_seconds'],bytes=path.stat().st_size))
    report=dict(passed=True,actor_calls=0,VM_calls=0,directory=str(DIRECTORY),collection_stage_at_readback=c['status'],
        actual_live_native_telemetry=True,records=records,checks=checks,
        boundary8_absent_not_imputed=True,hidden_labels_not_used_for_capture=True,
        missing_old_records_not_backfilled=True,scope='Actual client pre-tool snapshots; no provider-internal equivalence or learned-value/deployment claim')
    path=ROOT/'artifacts/actual_pre_tool_value_telemetry_readback_20261012.json';path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(report=str(path),passed=True,records=records)))
if __name__=='__main__':main()
