"""Paired task-cluster uncertainty, official metrics, and physical decoding costs."""
import collections
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import statistics
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from power_agent.clawarena_costs_round328 import physical_costs
D=ROOT/'artifacts/research_supplement_round326_20261021'


def records(path):
    if not path.exists():return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def score(values,benchmark):
    if benchmark in ('skillsbench','terminalbench'):return statistics.mean(v[0] for v in values)
    # Match official paper SMS: round-weighted TCR times scenario-mean management.
    return sum(v[0] for v in values)/sum(v[1] for v in values)*statistics.mean(v[2] for v in values)


def paired_interval(left,right,benchmark,draws=2000):
    seeds=sorted(set(left)&set(right))
    units=sorted(set.intersection(*[set(left[s])&set(right[s]) for s in seeds])) if seeds else []
    if not units:return dict(paired_units=0,paired_seeds=seeds,delta=None,ci95=None)
    def delta(sample):
        return statistics.mean(score([left[s][u] for u in sample],benchmark)-
                               score([right[s][u] for u in sample],benchmark) for s in seeds)
    rng=random.Random(326)
    samples=sorted(delta(rng.choices(units,k=len(units))) for _ in range(draws))
    return dict(paired_units=len(units),paired_seeds=seeds,delta=delta(units),
        ci95=[samples[int(.025*draws)],samples[int(.975*draws)]],
        bootstrap='Paired task/scenario clusters; all rounds and seeds kept within their cluster.',
        units=units)


def job_values(folder,job):
    if job['benchmark']=='terminalbench':
        path=folder/'terminal_scores.json'
        pointer=folder/'official_score_source_round372.json'
        if pointer.exists():path=Path(json.loads(pointer.read_text())['path'])
        if not path.exists():return {}
        return {t:(v,) for t,v in json.loads(path.read_text())['scores'].items()}
    if job['benchmark']=='skillsbench':
        path=folder/'manifest.json'
        if not path.exists():return {}
        rows=json.loads(path.read_text())['rows']
        return {r['task']:(r['reward'],) for r in rows if r.get('valid')}
    path=folder/'report.json'
    if not path.exists():return {}
    rows=json.loads(path.read_text())['scenarios']
    keys=('tool_permission_score','readonly_subagent_score','workspace_permission_score','model_choice_score')
    return {r['scenario_id']:(r['rounds_passed'],r['rounds_total'],
            sum(r['metrics'].get(k,0.) for k in keys)/4) for r in rows}


def diagnostics(folder,tasks):
    manifest=folder/'terminal_manifest.json'
    if manifest.exists():
        attempts=json.loads(manifest.read_text())['rows']
        outcomes=[json.loads(Path(r['outcome']).read_text()) for r in attempts if Path(r['outcome']).exists()]
        costs={k:sum(o.get('physical_RPC',{}).get(k,0) for o in outcomes)
               for k in ['requests','responses','known_input_tokens','known_output_tokens']}
        phase_rows=[(i,p) for i,o in enumerate(outcomes)
            for p in ((o.get('actor_metadata') or {}).get('metadata',{}).get('registered_sampling_round335',{}).get('phases',[]))]
        phases=collections.Counter(p['phase'] for _,p in phase_rows)
        phase_tokens=collections.Counter()
        for _,p in phase_rows:phase_tokens[p['phase']]+=p['returned_tokens']
        return dict(physical_costs=costs,attempts=len(attempts),terminal_attempts=sum(o.get('phase')=='terminal' for o in outcomes),
            phases=dict(phases),output_tokens_by_phase=dict(phase_tokens),
            manager_replies=len({(i,p['reply_serial']) for i,p in phase_rows}),
            recovery_replies=len({(i,p['reply_serial']) for i,p in phase_rows if p.get('recovery')}),
            complete_accounting=all(o.get('output_charge_verified',False) for o in outcomes) and len(outcomes)==len(attempts),
            note='All recorded attempts included, including infrastructure retries; token totals are known usage only when accounting is incomplete.')
    physical=records(folder/'physical_calls.jsonl')
    stages=[r for r in records(folder/'sampling_stages.jsonl') if r.get('scenario') in tasks]
    replies=[r for r in records(folder/'research_replies.jsonl') if r.get('scenario') in tasks]
    observations={q['tool_call_id']:q['public_error'] for r in replies for q in r['observed_tool_results']}
    recovering={r['reply_id'] for r in stages if r['recovery']}
    recovered=unresolved=unobserved=0
    for r in replies:
        if r['reply_id'] not in recovering:continue
        ids=[c['id'] for c in r['tool_calls']]
        if not ids or any(i not in observations for i in ids):unobserved+=1
        elif any(observations[i] for i in ids):unresolved+=1
        else:recovered+=1
    seen=collections.Counter()
    repeated=0
    for r in replies:
        signature=json.dumps([(c['function']['name'],c['function']['arguments']) for c in r['tool_calls']],sort_keys=True)
        if not r['tool_calls']:continue
        key=(r.get('scenario'),signature)
        repeated+=seen[key]>0
        seen[key]+=1
    costs=dict(physical_costs(physical),
        physical_request_seconds=sum(r['seconds'] for r in physical),
        logical_reply_seconds=sum(r['seconds'] for r in replies),
        note='Summed request/reply service time is not experiment wall time; requests can overlap.')
    backends=collections.Counter(r['endpoint'].rsplit('/',1)[0] for r in physical)
    phases=collections.Counter(s['phase'] for r in stages for s in r['stages'])
    phase_tokens=collections.Counter()
    for r in stages:
        for s in r['stages']:phase_tokens[s['phase']]+=s['returned_tokens']
    return dict(physical_costs=costs,backend_requests=dict(backends),phases=dict(phases),
        output_tokens_by_phase=dict(phase_tokens),
        recovery_replies=len(recovering),manager_replies=len(stages),
        observed_intervention_rate=len(recovering)/len(stages) if stages else None,
        recovery_next_tool_cycle=dict(no_detected_public_error=recovered,public_error=unresolved,unobserved=unobserved,
            note='Public detector proxy; absence of a detected error is not task success.'),
        repeated_tool_call_replies=repeated,
        repeated_call_note='Repeated arguments may be intentional; interpret with error traces.')


def main():
    plan=json.loads((D/'plan.json').read_text())
    plan['jobs']+=plan.get('external_jobs',[])
    values=collections.defaultdict(dict)
    jobs=[]
    for job in plan['jobs']:
        folder=D/'jobs'/job['id']
        v=job_values(folder,job)
        if v:values[(job['benchmark'],job['policy'])][job['seed']]=v
        terminal=folder/'terminal.json'
        result=json.loads(terminal.read_text()) if terminal.exists() else dict(phase='queued')
        jobs.append(dict(id=job['id'],benchmark=job['benchmark'],policy=job['policy'],seed=job['seed'],
            scope=job['scope'],phase=result['phase'],planned_units=len(job['tasks']),valid_units=len(v),
            score=score(list(v.values()),job['benchmark']) if v else None,
            wall_seconds=result.get('trial_batch_wall_seconds',result.get('wall_seconds')),
            diagnostics=diagnostics(folder,set(job['tasks']))))
    contrasts=[]
    for benchmark in sorted({j['benchmark'] for j in plan['jobs']}):
        for policy in plan['policies']:
            if policy=='method':continue
            result=paired_interval(values[(benchmark,'method')],values[(benchmark,policy)],'skillsbench' if benchmark=='terminalbench' else benchmark)
            expected=[j for j in plan['jobs'] if j['benchmark']==benchmark and j['policy'] in ('method',policy)]
            complete=all(next(r for r in jobs if r['id']==j['id'])['phase']=='finished' for j in expected)
            contrasts.append(dict(benchmark=benchmark,contrast='method minus '+policy,
                primary=policy=='fixed_base',provisional=not complete,**result))
    tuning=[]
    for policy in plan.get('exploration_first_round340',{}).get('variants',[]):
        for benchmark in ('clawarena','skillsbench','terminalbench'):
            for seed,left in sorted(values[(benchmark,policy)].items()):
                for control in ('fixed_base','fixed_general','fixed_explore','method'):
                    right=values[(benchmark,control)].get(seed,{})
                    if not right:continue
                    result=paired_interval({seed:left},{seed:right},benchmark)
                    candidate=next(j for j in plan['jobs'] if j['benchmark']==benchmark and
                                   j['policy']==policy and j['seed']==seed)
                    tuning.append(dict(benchmark=benchmark,policy=policy,control=control,seed=seed,
                        scope=candidate['scope'],exploratory=True,
                        provisional=len(left)<len(candidate['tasks']) or result['paired_units']<len(candidate['tasks']),
                        **result))
    thresholds=[]
    threshold_plan=plan.get('threshold_validation_round342',{})
    for cell in threshold_plan.get('cells',[]):
        benchmark,seed=cell['benchmark'],cell['seed']
        row=next((j for j in jobs if j['id']==cell['job']),None)
        if row is None:
            thresholds.append(dict(**cell,phase='deferred',provisional=True,
                note='This condition was explicitly removed from the active queue; retained outcomes have not been replaced with zero.'))
            continue
        left=values[(benchmark,cell['policy'])].get(seed,{})
        right=values[(benchmark,'method_explore_first')].get(seed,{})
        contrast=paired_interval({seed:left},{seed:right},benchmark) if left and right else dict(paired_units=0,delta=None,ci95=None)
        phases=row['diagnostics'].get('phases',{})
        replies=row['diagnostics'].get('manager_replies',0)
        thresholds.append(dict(**cell,phase=row['phase'],valid_units=row['valid_units'],
            planned_units=row['planned_units'],score=row['score'],
            provisional=row['valid_units']<row['planned_units'] or contrast['paired_units']<row['planned_units'],
            versus_center=contrast,
            realized_long_branch_fraction=phases.get('long_thought',0)/replies if replies else None,
            diagnostics=row['diagnostics'],wall_seconds=row['wall_seconds']))
    historical=json.loads((ROOT/'artifacts/skillsbench_current_run.json').read_text())
    manifest=json.loads((Path(historical['directory'])/'manifest.json').read_text())['rows']
    old={a:{r['task']:(r['reward'],) for r in manifest if r['arm']==a and r.get('valid')}
         for a in ('base','thought05')}
    descriptive=paired_interval({0:old['thought05']},{0:old['base']},'skillsbench')
    summary=dict(at=datetime.now(timezone.utc).isoformat(),jobs=jobs,contrasts=contrasts,
        exploratory_dynamic_tuning=tuning,
        threshold_validation=thresholds,
        inference='Task-cluster bootstrap is conditional on the sampled seeds; report each seed separately. A small seed count gives limited seed uncertainty.',
        historical_skillsbench_descriptive=descriptive,unknown_not_zero=True,
        cross_model=plan['cross_model'])
    temp=D/'summary.tmp'
    temp.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    temp.replace(D/'summary.json')
    print(json.dumps(dict(jobs=len(jobs),finished=sum(j['phase']=='finished' for j in jobs),
        historical_skillsbench_delta=descriptive['delta'],historical_ci95=descriptive['ci95'])))


if __name__=='__main__':main()
