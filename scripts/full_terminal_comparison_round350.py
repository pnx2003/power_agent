"""Compare first-valid task scores on explicit intersections, with historical Base."""
import csv
import fcntl
import json
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign

BASE=ROOT/'artifacts/tb21_analysis_qwen35_missing_scores_refill_round289_20261018.json'


def paired(left,right,tasks=None):
    common=sorted(set(left)&set(right) if tasks is None else set(tasks)&set(left)&set(right))
    n=len(common);a=sum(left[t] for t in common);b=sum(right[t] for t in common)
    return dict(n=n,left_passed=a,right_passed=b,left_rate=a/n if n else None,
        right_rate=b/n if n else None,delta_pp=100*(a-b)/n if n else None,
        wins=sum(left[t]>right[t] for t in common),losses=sum(left[t]<right[t] for t in common),
        ties=sum(left[t]==right[t] for t in common),tasks=common,
        left_only=sorted(set(left)-set(right)),right_only=sorted(set(right)-set(left)))


def report(root=campaign.D,base_path=BASE):
    with (root/'full_terminal_comparison_round350.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _report(root,base_path)


def _report(root,base_path):
    plan=json.loads((root/'plan.json').read_text())
    priority=plan['terminal_priority_round345']['priority']
    jobs={j['id']:j for j in plan['jobs'] if j['id'] in priority}
    base={}
    for row in json.loads(base_path.read_text())['records']:
        if row['arm']=='native_stats' and row['valid'] and row['reward'] in (0,1):
            base.setdefault(row['task'],row['reward'])
    scores={};coverage={}
    for name in priority:
        path=root/'jobs'/name/'terminal_scores.json'
        data=json.loads(path.read_text()) if path.exists() else dict(scores={})
        allowed=set(jobs[name]['tasks'])
        values={t:v for t,v in data['scores'].items() if t in allowed and v in (0,1)}
        scores[name]=values
        coverage[name]=dict(valid=len(values),planned=len(allowed),passed=sum(values.values()),
            policy=jobs[name]['policy'],seed=jobs[name]['seed'],
            length_boundary=jobs[name].get('policy_overrides',{}).get('length_boundary'),
            missing=sorted(allowed-set(values)),complete=set(values)==allowed)
    vs_base={name:paired(values,base) for name,values in scores.items()}
    active=[name for name in priority if scores[name]]
    global_tasks=set(base)
    for name in priority:global_tasks&=set(scores[name])
    active_tasks=set(base)
    for name in active:active_tasks&=set(scores[name])
    pairs=[]
    for i,left in enumerate(priority):
        for right in priority[i+1:]:
            if jobs[left]['seed']==jobs[right]['seed']:
                pairs.append(dict(left=left,right=right,seed=jobs[left]['seed'],**paired(scores[left],scores[right])))
    universe=set().union(*(set(j['tasks']) for j in jobs.values()))
    result=dict(at=campaign.now(),benchmark='terminalbench2.1',coverage=coverage,
        baseline=dict(source=str(base_path),valid=len(base),passed=sum(base.values()),
            missing=sorted(universe-set(base)),seed=2026106101,
            temperature=1,top_p=1,top_k=-1,presence_penalty=0,
            interpretation='Historical reference; different seed, sampling policy and harness snapshot. Not a same-seed controlled rerun.'),
        versus_base=vs_base,same_seed_candidate_pairs=pairs,
        all_candidates_common=dict(tasks=sorted(global_tasks),n=len(global_tasks),
            versus_base={name:paired(scores[name],base,global_tasks) for name in priority}),
        started_candidates_common=dict(candidates=active,tasks=sorted(active_tasks),n=len(active_tasks),
            versus_base={name:paired(scores[name],base,active_tasks) for name in active}),
        notes=['First valid official score retained, including zero; missing or infrastructure failures are excluded, never zero.',
            'Incomplete intersections can favor faster tasks. Do not rank full-benchmark performance before completion.',
            'Tuning and validation seeds reported separately; no best-seed or best-retry selection.',
            'All-candidate intersection remains empty until every queued candidate has valid results.'])
    campaign.write(root/'full_terminal_comparison_round350.json',result)
    target=root/'full_terminal_comparison_round350.csv'
    with target.with_suffix('.csv.tmp').open('w',newline='') as f:
        fields=['candidate','seed','valid','planned','common_n','method_passed','base_passed','method_rate','base_rate','delta_pp','wins','losses','ties']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for name,p in vs_base.items():
            c=coverage[name]
            writer.writerow(dict(candidate=name,seed=c['seed'],valid=c['valid'],planned=c['planned'],common_n=p['n'],
                method_passed=p['left_passed'],base_passed=p['right_passed'],method_rate=p['left_rate'],
                base_rate=p['right_rate'],delta_pp=p['delta_pp'],wins=p['wins'],losses=p['losses'],ties=p['ties']))
    target.with_suffix('.csv.tmp').replace(target)
    return result


if __name__=='__main__':
    result=report()
    print(json.dumps(dict(at=result['at'],coverage={k:{x:v for x,v in c.items() if x!='missing'} for k,c in result['coverage'].items()},versus_base={k:{x:v for x,v in p.items() if x not in ('tasks','left_only','right_only')} for k,p in result['versus_base'].items()}),ensure_ascii=False))
