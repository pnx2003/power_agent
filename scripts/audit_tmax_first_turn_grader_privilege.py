"""Audit existing causal first-feedback records; no network/model/fit or future inputs."""
import collections
import json
from pathlib import Path

BASE=Path('artifacts/verified_public_rollout_audit_round29_20261012')

def main():
    public=[json.loads(x) for x in (BASE/'verified_source_public_prefixes.jsonl').read_text().splitlines()]
    source_cache={}
    output=[]
    markers={'official_completion':'Test execution complete.', 'reward_line':'Reward:',
             'official_test_path':'/tests/test.sh', 'reward_file_path':'reward.txt',
             'submit_marker':'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'}
    counts=collections.Counter()
    for p in public:
        source=p['source_file']
        if source not in source_cache: source_cache[source]=json.loads(Path(source).read_text())
        raw=source_cache[source][p['record_index']]
        req=raw.get('request_info') or {}; state=req.get('rollout_state') or {}
        rewards=state.get('rewards') or []
        feedback=p['first_tool_feedback_raw']; head=p['first_assistant_raw']
        head_flags={k:v in head for k,v in markers.items()}
        feedback_flags={k:v in feedback for k,v in markers.items()}
        row={'source_file':source,'record_index':p['record_index'],'task_ids':p['task_ids'],
             'final_recorded_step_count':state.get('step_count'),
             'step_count_equals_one':state.get('step_count')==1,
             'first_recorded_step_reward':rewards[0] if rewards else None,
             'first_reward_nonzero':bool(rewards and rewards[0]!=0),
             'single_step_terminal_record':state.get('step_count')==1 and state.get('done') is True,
             'first_step_done_flag_directly_recorded':None,
             'first_head_privilege_markers':head_flags,'first_feedback_privilege_markers':feedback_flags,
             'first_feedback_suppressed_as_official_grader':p.get('feedback_missing_reason')=='first_tool_response_is_official_grading_not_public_prefix',
             'first_feedback_available':bool(feedback)}
        output.append(row); counts['rows']+=1
        for key in ['step_count_equals_one','first_reward_nonzero','single_step_terminal_record','first_feedback_suppressed_as_official_grader','first_feedback_available']:counts[key]+=int(row[key])
        for key,value in head_flags.items():counts['head_'+key]+=int(value)
        for key,value in feedback_flags.items():counts['feedback_'+key]+=int(value)
    (BASE/'first_turn_grader_privilege_rows.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in output))
    report={'counts':dict(counts),'scope':'Existing131 causal-first-tool records only; no new downloads',
            'source_semantics':{'original_code':'archived_upstream_open_instruct_environments_swerl_vanillux_sandbox.py:454-513',
                               'submit':'submit marker in actual shell output routes to _run_tests, which replaces shell feedback with official grader stdout/Reward',
                               'first_done':'Only final rollout_state.done is serialized, not a vector of each-step done. No single-step terminal records observed; absence of first-grader markers is observed, not invented per-step done metadata.',
                               'cumulative_tool_outputs':'request_info.tool_outputs is a cumulative string, never used as a first-feedback boundary'},
            'interpretation':'No observed first-feedback grader/submit privilege in these131 rows. This is sample-specific and does not authorize hidden grading as future critic input.',
            'future_rule':'Preserve true first shell observation when separately recorded; grader additions must be separate privileged stratum, never silently mixed. If shell output is replaced by grader response and unavailable, public feedback stays missing.',
            'network_encoder_fit_actor_vm_calls':0}
    (BASE/'first_turn_grader_privilege_audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))

if __name__=='__main__':main()
