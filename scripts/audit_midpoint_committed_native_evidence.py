"""Public pre-tool native resource readback; no verifier files are opened."""
import json
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path('/cpfs01/pnx/power_agent')
LAUNCH=ROOT/'artifacts/paired_midpoint_first_c19_endpoint_refill1_launch_round25_20261012.json'
OUTPUT=ROOT/'artifacts/paired_midpoint_committed_native_evidence_round26_20261012.json'
def main():
    launch=json.loads(LAUNCH.read_text());rows=[]
    for role in launch['roles']:
        directory=Path(role['trial_namespace'])/role['trial_name'];c=json.loads((directory/'collection.json').read_text())
        prefix=[json.loads(Path(c['midpoint_arrivals'][str(i)]['prefix_path']).read_text())for i in (0,1)]
        charges=[json.loads(Path(c['midpoint_native_charge_paths'][str(i)]).read_text())for i in (0,1)]
        heads=[c['head_records'][str(i)]['cost']for i in (0,1)];used0=c['midpoint_initial_used'];P=c['prefix_used_tokens'];b0=8192-P-sum(heads);M=b0//2
        used=[r['branch_used_tokens']for r in prefix];d=[u-used0[i]for i,u in enumerate(used)];b=b0-sum(d);states=c['midpoint_branch_resource_states'];deadline=c['midpoint_common_absolute_deadline'];commit=c['midpoint_commit_monotonic'];resume={str(k):v for k,v in c['midpoint_resumed_roles'].items()}
        rpc_counts=[len(q['rpc_charge_records'])for q in charges]
        checks=dict(initial_P0=P==0,paid_head_b0=b0==c['midpoint_initial_common_b']==c['common_remaining_tokens'],
            initial_used=used0==[P+x for x in heads],bridge_M=M==c['midpoint_bridge_cap_per_branch'],
            bridge_limits=c['midpoint_bridge_limits']==[u+M for u in used0],
            actual_rpc_token_usage=all(sum(x['completion_tokens']for x in q['rpc_charge_records'])==q['used']==used[i] and all(x['completion_tokens']==x['completion_token_ids_count']-x['continuation_prefix_tokens']for x in q['rpc_charge_records'])for i,q in enumerate(charges)),
            complete_raw_response_equal=all(q['current_raw_response']==prefix[i]['current_raw_response'] and q['current_raw_response']['extra']['generation_status']=='complete'for i,q in enumerate(charges)),
            actual_K4=all(sum(any(cmd['keystrokes'].strip()for cmd in t['commands'])for t in r['input_public_history'])==4 and r['controller_resources']['prefix_state']['meaningful_actions']==4 for r in prefix),
            controller_limits_unchanged=all(r['controller_resources']['limits']==c['primary_prefix_controller_resources']['limits']==c['secondary_prefix_controller_resources']['limits']for r in prefix),
            d_within_M=all(0<=x<=M for x in d),common_tail_positive=b>0 and b==c['midpoint_common_remaining_tokens'],
            actual_common_tail_limits=all(s==dict(used=used[i],limit=used[i]+b,remaining=b)for i,s in enumerate(states)),
            ceiling_L8192=P+sum(heads)+sum(d)+b==8192,
            actual_owned_pause_before_commit=c['midpoint_all_owned_containers_paused_at_commit']is True and all(r['native_container_paused']is True and q['captured_monotonic']<=r['arrival_monotonic']<=commit for r,q in zip(prefix,charges)),
            actual_owned_resume_after_commit=c['midpoint_all_owned_containers_resumed']is True and all(t>=commit for t in resume.values())and not c.get('midpoint_resume_error'),
            original_absolute_deadline=deadline==c['common_absolute_deadline']==c['original_deadline']and all(r['absolute_deadline']==q['absolute_deadline']==deadline for r,q in zip(prefix,charges))and commit<deadline,
            no_hidden_input=all(r['hidden_verifier_read']is False for r in prefix))
        rows.append(dict(role=role['role'],directory=str(directory),all_public_resource_checks_passed=all(checks.values()),checks=checks,
            heads=heads,used0=used0,b0=b0,M=M,actual_bridge_costs=d,bMid=b,actual_midpoint_used=used,
            actual_rpc_counts=rpc_counts,partial_response_counts=[sum(x['generation_status']=='length'for x in q['rpc_charge_records'])for q in charges],
            mid_commit_resource_states=states,actual_native_charge_paths=c['midpoint_native_charge_paths'],
            deadline=deadline,common_remaining_seconds_at_commit=c['midpoint_common_remaining_seconds'],
            mid_commit_monotonic=commit,resume_monotonic=resume,
            supervised_label_validity_not_assessed=True))
    report=dict(at=datetime.now(timezone.utc).isoformat(),passed=all(r['all_public_resource_checks_passed']for r in rows),rows=rows,
        model_calls=0,SDK_calls=0,official_verifier_files_opened=False,
        scope='Actual client native charge arithmetic and completed owned pause/inspect/resume under original deadline; no server-internal state, exchangeability, solo-transport or deployment gain certificate')
    OUTPUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(passed=report['passed'],output=str(OUTPUT),summary=[{k:r[k]for k in ('role','heads','actual_bridge_costs','bMid','actual_rpc_counts','partial_response_counts')}for r in rows])))
if __name__=='__main__':main()
