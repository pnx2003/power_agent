"""Read-only mechanism and success-coverage analysis of frozen trajectories."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser

ROOT=Path('/cpfs01/pnx/power_agent')
ART=ROOT/'artifacts'
TAG='qwen35_two_methods_seven_hosts_round285_20261018'
DEST=ART/'sampling_trajectory_diagnosis_round286_20261018'
ARMS=['length_thought_native','native_screen_feedback_recipe']


def read(path):
    return json.loads(Path(path).read_text())


def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def rows(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.endswith('\n'):
                    yield json.loads(line)


def trace(record, detailed=False):
    directory=Path(record['outcome']).parent
    counts=Counter();stages=[];modes=[];samples=[];interrupted=[];details=[]
    parser=TerminusJSONPlainParser()
    for event in rows(directory/'agent/cumulative_mcmc_events.jsonl'):
        kind=event.get('event');counts[kind]+=1
        if kind=='length_thought_recipe_stage':
            stages.append({k:v for k,v in event.items() if k not in ['event','stage','timestamp']})
        elif kind=='native_screen_feedback_mode':
            modes.append(dict(sample_id=event['sample_id'],recovery=event['recovery'],
                              public_delta=event['public_delta'][:2000]))
        elif kind=='sampling_interrupted':
            interrupted.append(dict(reason=event.get('reason'),message=event.get('message')))
        elif kind=='sample':
            action=parser.parse_response(event['response'])
            commands=action.commands
            samples.append(dict(sample_id=event['sample_id'],tokens=len(event.get('completion_token_ids',[])),
                task_complete=action.is_task_complete,commands=len(commands),
                empty_poll=bool(commands) and all(not c.keystrokes for c in commands)))
            if detailed:
                details.append(dict(sample_id=event['sample_id'],response=event.get('response'),
                    observation=event.get('observation'),terminal_output=event.get('terminal_output'),
                    commands=[dict(keystrokes=c.keystrokes,duration=c.duration) for c in commands],
                    parser_error=action.error,analysis=action.analysis,plan=action.plan))
    steps=[dict(temperature=r.get('temperature'),presence_penalty=r.get('presence_penalty'),
                top_k=r.get('top_k'),output_tokens=r.get('output_tokens'))
           for r in rows(directory/'agent/code_recipe_steps_round157.jsonl')]
    long_stages=[s for s in stages if s['phase']=='long_thought']
    long_replies=sorted({s['reply_serial'] for s in long_stages})
    groups={}
    for stage in stages:
        groups.setdefault(stage['reply_serial'],[]).append(stage)
    capped=[serial for serial,items in groups.items()
            if items[0].get('prefix_reply_tokens',0)+sum(s['returned_tokens'] for s in items)>=80000]
    verifier=directory/'verifier/test-stdout.txt'
    text=verifier.read_text(errors='replace') if verifier.exists() else ''
    result=dict(task=record['task'],arm=record['arm'],outcome=record['outcome'],valid=record['valid'],
        reward=record['reward'],reused=record.get('reused'),events=dict(counts),
        published_samples=len(samples),published_reply_tokens=sum(s['tokens'] for s in samples),
        empty_poll_samples=sum(s['empty_poll'] for s in samples),
        final_declared_complete=samples[-1]['task_complete'] if samples else None,
        published_80k_samples=[s['sample_id'] for s in samples if s['tokens']>=80000],
        long_thought_replies=long_replies,long_thought_requests=len(long_stages),
        long_thought_tokens=sum(s['returned_tokens'] for s in long_stages),
        long_thought_natural_close=sum(s['natural_thought_close'] for s in long_stages),
        length_reply_80k_caps=capped,length_stages=stages,
        recovery_modes=sum(m['recovery'] for m in modes),
        recovery_returned_requests=sum(s['presence_penalty']==1.5 for s in steps),
        all_returned_recipe_requests=len(steps),
        returned_tokens=sum(s['output_tokens'] or 0 for s in steps),
        recovery_tokens=sum(s['output_tokens'] or 0 for s in steps if s['presence_penalty']==1.5),
        recovery_events=modes,interruptions=interrupted,
        failed_tests=re.findall(r'^FAILED (.+)$',text,re.M),
        passed_tests=re.findall(r'^PASSED (.+)$',text,re.M),verifier_stdout=str(verifier))
    if detailed:
        save(DEST/'cases'/(record['arm']+'--'+record['task']+'.json'),dict(**result,samples=details))
    # Stage records and public panes are retained in case files; aggregate
    # records keep only counts to avoid duplicating the source trajectories.
    result.pop('length_stages');result.pop('recovery_events')
    return result


def main():
    DEST.mkdir(exist_ok=True);(DEST/'cases').mkdir(exist_ok=True)
    analysis=read(ART/('tb21_analysis_'+TAG+'.json'))
    native=read(ART/TAG/'round90_native_reference.json')
    by={arm:{r['task']:r for r in analysis['records'] if r['arm']==arm and r['valid']} for arm in ARMS}
    by['round90_native']={r['task']:dict(r,arm='round90_native') for r in native['records'] if r['valid']}
    common=set.intersection(*(set(v) for v in by.values()))
    successes={arm:{t for t in common if records[t]['reward']==1} for arm,records in by.items()}
    union=set.union(*successes.values())
    pool=dict(common_valid_tasks=len(common),task_names=sorted(common),
        successes={k:len(v) for k,v in successes.items()},
        success_union=len(union),all_three_fail=len(common-union),
        correct_trajectory_observed_in_any_run=sorted(union),
        native_only=sorted(successes['round90_native']-successes[ARMS[0]]-successes[ARMS[1]]),
        methods_rescue_native=sorted((successes[ARMS[0]]|successes[ARMS[1]])-successes['round90_native']),
        method_success_union=len(successes[ARMS[0]]|successes[ARMS[1]]),
        note='Post-hoc coverage upper bound over independent completed runs. Not an online selector, not same-state alternatives, not a deployed success rate.')
    case_tasks={'openssl-selfsigned-cert','password-recovery','pytorch-model-recovery',
        'sqlite-db-truncate','portfolio-optimization','filter-js-from-html','regex-log',
        'qemu-startup','build-pmars','crack-7z-hash','model-extraction-relu-logits',
        'mailman','largest-eigenval','log-summary-date-ranges'}
    records=[]
    for record in analysis['records']:
        if record['phase']=='terminal':
            records.append(trace(record,detailed=record['task'] in case_tasks))
    for record in native['records']:
        if record['phase']=='terminal' and record['task'] in case_tasks:
            records.append(trace(dict(record,arm='round90_native'),detailed=True))
    totals={}
    for arm in ARMS:
        items=[r for r in records if r['arm']==arm]
        triggered=[r for r in items if (r['long_thought_requests'] if arm==ARMS[0] else r['recovery_returned_requests'])]
        totals[arm]=dict(ended=len(items),valid=sum(r['valid'] for r in items),
            successes=sum(r['valid'] and r['reward']==1 for r in items),
            published_samples=sum(r['published_samples'] for r in items),
            returned_requests=sum(r['all_returned_recipe_requests'] for r in items),
            triggered_tasks=len(triggered),triggered_task_names=[r['task'] for r in triggered],
            triggered_valid=sum(r['valid'] for r in triggered),
            triggered_successes=sum(r['valid'] and r['reward']==1 for r in triggered),
            long_thought_requests=sum(r['long_thought_requests'] for r in items),
            long_thought_replies=sum(len(r['long_thought_replies']) for r in items),
            long_thought_natural_close=sum(r['long_thought_natural_close'] for r in items),
            long_thought_tokens=sum(r['long_thought_tokens'] for r in items),
            recovery_returned_requests=sum(r['recovery_returned_requests'] for r in items),
            recovery_tokens=sum(r['recovery_tokens'] for r in items),
            empty_poll_samples=sum(r['empty_poll_samples'] for r in items),
            interrupts=dict(Counter(e['reason'] for r in items for e in r['interruptions'])),
            interruption_messages=dict(Counter((e['reason']+': '+str(e['message'])) for r in items for e in r['interruptions'])),
            event_counts=dict(sum((Counter(r['events']) for r in items),Counter())))
    result=dict(at=datetime.now(timezone.utc).isoformat(),source_analysis_at=analysis['at'],
        primary_native='round90 base80k',includes_original16=True,coverage=pool,
        efficacy_cost_snapshot={arm:dict(
            valid_pairs=analysis['primary_summary'][arm]['versus_native']['pairs'],
            method_successes=analysis['primary_summary'][arm]['versus_native']['candidate_successes'],
            native_successes=analysis['primary_summary'][arm]['versus_native']['reference_successes'],
            cost_pairs=analysis['primary_summary'][arm]['native_cost']['fully_accounted_same_task_pairs']['pairs'],
            cost_ratios=analysis['primary_summary'][arm]['native_cost']['fully_accounted_same_task_pairs']['candidate_over_native_ratios']) for arm in ARMS},
        mechanism_totals=totals,records=records,new_model_calls=0,new_environment_calls=0,
        hidden_grader_information_sent_to_actors=False,
        scope='Existing completed task scores, public trajectories and original terminal verifier output. In-progress paths excluded. A locally passing check is not a correct whole-task trajectory; an unexecuted complete reply is not a verified solution.')
    save(DEST/'analysis.json',result)
    print(json.dumps({k:result[k] for k in ['source_analysis_at','coverage','mechanism_totals']},ensure_ascii=False))


if __name__=='__main__':
    main()
