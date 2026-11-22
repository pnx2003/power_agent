"""Actual inference costs; matched TB tasks and completed non-audio Claw runs."""
import csv
import json
from pathlib import Path
import statistics
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/paper_cost_comparison_round465_20261101'
PAPER=ROOT/'artifacts/paper_skills_round458_20261101/baseline/jobs'


def read(path):
    return json.loads(path.read_text())


def physical(paths):
    totals=dict(requests=0,responses=0,input_tokens=0,output_tokens=0,
                cached_input_tokens=0,failed_requests=0,known_request_seconds=0.)
    phases={}
    for path in paths:
        for line in path.open():
            if not line.endswith('\n'):continue
            record=json.loads(line);usage=record.get('usage') or {}
            totals['requests']+=1
            totals['responses']+=bool(usage)
            totals['input_tokens']+=usage.get('prompt_tokens',0) or 0
            totals['output_tokens']+=usage.get('completion_tokens',0) or 0
            totals['cached_input_tokens']+=(usage.get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0
            totals['failed_requests']+=record.get('status')!=200
            totals['known_request_seconds']+=record.get('seconds') or 0
            label=record.get('phase','unknown')
            phases[label]=phases.get(label,0)+1
    return dict(totals,phases=phases)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    tb_folders={
        'ours':ROOT/'artifacts/progress_exploration_round355_20261025/jobs/38_typed_adaptive_stall_s111',
        'GWA':PAPER/'terminalbench_gwa_author',
        'Sentinel':PAPER/'terminalbench_sentinel_author',
    }
    scores={name:read(path/'terminal_scores.json') for name,path in tb_folders.items()}
    common=sorted(set.intersection(*(set(d['scores']) for d in scores.values())))
    tb=[];details=[]
    for name,score in scores.items():
        selected=[]
        for task in common:
            outcome_path=Path(score['selected_outcomes'][task]);outcome=read(outcome_path)
            rpc=outcome['physical_RPC']
            row=dict(method=name,task=task,reward=score['scores'][task],
                     requests=rpc['requests'],responses=rpc['responses'],
                     input_tokens=rpc['known_input_tokens'],output_tokens=rpc['known_output_tokens'],
                     attempt_wall_seconds=outcome.get('seconds'),source=str(outcome_path))
            selected.append(row);details.append(row)
        n=len(selected)
        tb.append(dict(method=name,n=n,passed=sum(r['reward']==1 for r in selected),
            requests=sum(r['requests'] for r in selected),
            input_tokens=sum(r['input_tokens'] for r in selected),
            output_tokens=sum(r['output_tokens'] for r in selected),
            mean_attempt_wall_seconds=statistics.mean(r['attempt_wall_seconds'] for r in selected),
            median_attempt_wall_seconds=statistics.median(r['attempt_wall_seconds'] for r in selected)))
    for row in tb:
        for key in ['requests','input_tokens','output_tokens']:
            row[key+'_per_task']=row[key]/row['n']
            row[key+'_relative_to_ours']=row[key]/tb[0][key]

    main_root=ROOT/'artifacts/clawarena_phase_exploration_round367_20261025'
    main_cases=[j for j in read(main_root/'plan.json')['cases']
                if j['profile']=='confirm375_ablate_error_types_s111']
    journals=[];main_pass=main_rounds=0
    for case in main_cases:
        selection=read(main_root/'cases'/case['id']/'selected.json')
        folder=Path(selection['metadata_path']).parents[3]
        assert (folder/'physical_calls.jsonl').exists()
        journals.append(folder/'physical_calls.jsonl')
        main_pass+=selection['passed'];main_rounds+=selection['rounds']
    claw=[dict(method='ours',scenarios=len(main_cases),rounds=main_rounds,passed=main_pass,
               **physical(journals))]
    for name,folders in [
        ('Sentry',[PAPER/'clawarena_sentry_author_stream0',PAPER/'clawarena_sentry_author_stream1']),
        ('Sentinel',[ROOT/'artifacts/sentinel_audit_round459_20261101/sentinel_full'])]:
        reports=[read(f/'report.json') for f in folders]
        rows=[s for r in reports for s in r['scenarios']]
        claw.append(dict(method=name,scenarios=len(rows),rounds=sum(s['rounds_total'] for s in rows),
            passed=sum(s['rounds_passed'] for s in rows),**physical([f/'physical_calls.jsonl' for f in folders])))
    for row in claw:
        for key in ['requests','input_tokens','output_tokens']:
            row[key+'_per_scenario']=row[key]/row['scenarios']
            row[key+'_relative_to_ours']=row[key]/claw[0][key]

    # Preserve the actual cost of failed Sentry validation separately. These
    # infrastructure-invalid attempts are not scored benchmark trajectories.
    smoke=PAPER.parent/'smoke/terminalbench_sentry_author_smoke'
    failures=[]
    for item in read(smoke/'terminal_manifest.json')['rows']:
        p=Path(item['outcome'])
        if p.exists():
            x=read(p)
            failures.append(dict(attempt=item['attempt'],requests=x.get('physical_RPC',{}).get('requests',0),
                input_tokens=x.get('physical_RPC',{}).get('known_input_tokens',0),
                output_tokens=x.get('physical_RPC',{}).get('known_output_tokens',0),
                error=(x.get('original_exception') or {}).get('exception_message')))
    result=dict(at=time.time(),model='Qwen3.5-35B-A3B',seed=111,terminalbench=dict(
        tasks=common,results=tb,valid_available={k:v['valid'] for k,v in scores.items()}),
        clawarena=dict(scope='19 non-audio scenarios /121 rounds',results=claw,
            gwa_incomplete_cost=physical([PAPER/'clawarena_gwa_author/physical_calls.jsonl'])),
        sentry_invalid_tb_validation_attempts=failures,
        methodology=[
            'TB uses the exact intersection of valid task IDs, first valid selected outcome including zero.',
            'Claw journals include manager, worker and auxiliary baseline model calls; preflight journals excluded.',
            'Our completed Claw run is historical; same task suite, not contemporaneous same-load latency evidence.',
            'Input tokens are recorded prompt tokens including cached portions when included by backend; cache metadata is incomplete.',
            'Request seconds are sums over concurrent calls, not end-to-end elapsed time.',
            'TB attempt wall includes harness overhead and heterogeneous scheduling; not controlled model latency.',
            'Failures/retries, calibration, embeddings CPU work, GPU idle time, VM provisioning and billing are not included in selected-valid inference costs.',
            'Sentry invalid validation costs and current incomplete GWA Claw cost are reported separately, not normalized as complete runs.',
            'No monetary costs inferred without actual resource prices.'
        ])
    (OUT/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    with (OUT/'tb_matched_tasks.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(details[0]));writer.writeheader();writer.writerows(details)
    print(json.dumps(dict(tb=tb,claw=claw,sentry_invalid_attempts=len(failures)),indent=2))


if __name__=='__main__':main()
