"""Replay saved public observations and check actual sampling and physical costs."""
from bisect import bisect_right
from collections import Counter,defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from power_agent.clawarena_costs_round328 import physical_costs
from power_agent.clawarena_feedback_signal_round309 import tool_error
from power_agent.clawarena_feedback_round328 import tool_error as candidate_errors
from power_agent.research_sampling_round326 import POLICIES,stage_plan


def records(path):
    if not path.exists():return []
    return [json.loads(line) for line in path.open() if line.endswith('\n')]


def audit_run(directory,runs,adaptive):
    physical=records(directory/'physical_calls.jsonl')
    stages=[r for r in records(directory/'sampling_stages.jsonl') if r['role']=='main']
    by_reply=defaultdict(list)
    for r in physical:by_reply[r['reply_id']].append(r)
    violations=[]
    phases=Counter()
    timelines=defaultdict(list)
    for r in stages:
        timelines[r['scenario']].append((datetime.fromisoformat(r['at']).timestamp(),r))
        if sum(s['returned_tokens'] for s in r['stages'])!=r['generated_tokens']:
            violations.append(dict(reply_id=r['reply_id'],kind='generated_token_sum'))
        if r['generated_tokens']>24000:
            violations.append(dict(reply_id=r['reply_id'],kind='reply_token_cap'))
        calls=by_reply[r['reply_id']]
        if calls:
            if r['logical_usage']['prompt_tokens']!=calls[0]['usage']['prompt_tokens']:
                violations.append(dict(reply_id=r['reply_id'],kind='duplicated_logical_input'))
            if r['logical_usage']['completion_tokens']!=sum(c['usage']['completion_tokens'] for c in calls):
                violations.append(dict(reply_id=r['reply_id'],kind='output_accounting'))
        for s in r['stages']:
            phases[s['phase']]+=1
            if adaptive:
                expected,_,_,_=stage_plan(POLICIES['method'],r['recovery'],s['phase']!='action',
                    s['prefix_reply_tokens'],24000-s['prefix_reply_tokens'])
            else:
                expected=dict(temperature=.6,top_p=.95,top_k=20,presence_penalty=0.)
            if expected!=s['parameters']:
                violations.append(dict(reply_id=r['reply_id'],kind='sampling_parameters'))
    for values in timelines.values():values.sort(key=lambda x:x[0])
    matched=unmatched=0
    feedback_mismatches=[]
    candidate_changes=Counter()
    observed_call_ids=set()
    for p in runs.glob('*/s_*/work/sessions/main.jsonl'):
        scenario=p.parents[2].name
        timeline=timelines[scenario]
        times=[t for t,r in timeline]
        messages=[]
        for row in records(p):
            role=row.get('role')
            if role not in ('system','user','assistant','tool_result'):continue
            if role=='assistant':
                expected=bool(tool_error(messages))
                j=bisect_right(times,row['timestamp'])-1
                if j>=0 and row['timestamp']-times[j]<1:
                    matched+=1
                    actual=timeline[j][1]
                    if adaptive and actual['recovery']!=expected:
                        feedback_mismatches.append(dict(scenario=scenario,reply_id=actual['reply_id']))
                else:unmatched+=1
                if bool(candidate_errors(messages))!=expected:candidate_changes[scenario]+=1
                observed_call_ids.update(c['id'] for c in row.get('tool_calls',[]))
            content=row.get('content','')
            content+=''.join('\n<system-reminder>'+s+'</system-reminder>' for s in row.get('system_reminders',[]))
            content+=''.join('\n<task-notification>'+s+'</task-notification>' for s in row.get('task_notifications',[]))
            messages.append(dict(role='tool' if role=='tool_result' else role,content=content))
    cached_ids={i for r in records(directory/'clawarena_reasoning_history.jsonl') if r['role']=='main' for i in r['call_ids']}
    normalization=records(directory/'clawarena_history_normalization.jsonl')
    return dict(directory=str(directory),manager_replies=len(stages),
        sampling_violations=violations,phase_counts=dict(phases),
        thinking_closed_replies=sum(r['natural_thought_close'] for r in stages),
        public_feedback_replay=dict(matched_replies=matched,unmatched_replies=unmatched,
            mismatches=feedback_mismatches,note='Only persisted assistant turns can be replayed; in-flight turns are not yet saved.'),
        reasoning_history=dict(persisted_manager_tool_calls=len(observed_call_ids),
            calls_with_cached_native_reasoning=len(observed_call_ids&cached_ids),
            total_restored_turns=sum(r['restored_assistant_turns'] for r in normalization)),
        corrected_physical_costs=physical_costs(physical),
        old_attributed_only_costs=physical_costs([r for r in physical if r.get('scenario')]),
        context_budget_clips=len(records(directory/'context_budget.jsonl')),
        gateway_errors=len(records(directory/'gateway_errors.jsonl')),
        feedback_candidate=dict(revision='round328',active_in_this_run=False,
            newly_detected_reply_windows=sum(candidate_changes.values()),by_scenario=dict(candidate_changes),
            scope='Explicit FFmpeg failure lines inside a public Bash result, including exit=0.'))


def main():
    method=ROOT/'artifacts/clawarena_team_method_round325_20261021'
    base=ROOT/'artifacts/research_supplement_round326_20261021/jobs/01_clawarena_fixed_base_s111'
    result=dict(at=datetime.now(timezone.utc).isoformat(),
        method=audit_run(method,method/'thought05/runs',True),
        base=audit_run(base,base/'runs',False),
        interpretation='No live policy changes. Cost correction changes reporting only. Feedback extension is an opt-in candidate and is not mixed into current or registered runs.')
    dest=method/'harness_audit_round328'
    dest.mkdir(exist_ok=True)
    temp=dest/'audit.tmp';temp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');temp.replace(dest/'audit.json')
    print(json.dumps({a:{k:result[a][k] for k in ['manager_replies','sampling_violations','phase_counts','public_feedback_replay','reasoning_history','feedback_candidate']} for a in ['method','base']},ensure_ascii=False))


if __name__=='__main__':main()
