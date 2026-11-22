"""Aggregate the registered arms without selecting seeds or completed easy subsets."""
import collections
import json
from pathlib import Path
import sys
import time
import numpy as np
R=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(R))
from scripts.analyze_evidence_round593 import read,score_rows
D=R/'artifacts/paper_confirmation_round628_20261121'


def main():
    registration=read(D/'registration.json')
    groups=collections.defaultdict(lambda:collections.defaultdict(dict))
    expected=collections.defaultdict(set)
    sources=[]
    for job in registration['jobs']:
        spec=read(Path(job['folder'])/'job.json')
        values=score_rows(spec)
        key=(job['domain'],job['partition'],job['arm'])
        expected[key].update(spec['tasks'])
        groups[key][job['seed']].update(values)
        sources.append(dict(id=job['id'],completed=len(values),planned=job['planned'],folder=job['folder']))
    # Also construct full Automation cohorts; partial120 remains a separately declared analysis.
    for arm in ['fcd','matched_static','separate_phases']:
        key=('automation','full',arm)
        for part in ['stratified120','remaining480']:
            original=('automation',part,arm)
            expected[key].update(expected[original])
            for seed,values in groups[original].items():groups[key][seed].update(values)
    rows=[]
    for key,seeds in groups.items():
        complete=all(set(seeds.get(seed,{}))==expected[key] for seed in registration['seeds'])
        scores={seed:sum(v[0] for v in values.values())/sum(v[1] for v in values.values())
                for seed,values in seeds.items() if values}
        rows.append(dict(domain=key[0],partition=key[1],arm=key[2],complete=complete,
            tasks_per_seed=len(expected[key]),completed={s:len(v) for s,v in seeds.items()},
            observed_seed_means=scores,full_three_seed_mean=float(np.mean(list(scores.values()))) if complete else None))
    comparisons=[]
    rng=np.random.default_rng(6283101)
    for domain,part,controls in [('claw','full',['matched_static','random_timing']),
                                 ('automation','stratified120',['matched_static','separate_phases']),
                                 ('automation','full',['matched_static','separate_phases'])]:
        for control in controls:
            a,b=(domain,part,'fcd'),(domain,part,control)
            keys=sorted(expected[a])
            complete=bool(keys) and all(set(groups[k].get(s,{}))==set(keys) for k in [a,b] for s in registration['seeds'])
            if not complete:
                comparisons.append(dict(domain=domain,partition=part,control=control,complete=False))
                continue
            arrays={k:np.array([[groups[k][s][task] for task in keys] for s in registration['seeds']],dtype=float) for k in [a,b]}
            def difference(si,ti):
                means=[]
                for key in [a,b]:
                    selected=arrays[key][si[:,None],ti[None,:],:]
                    means.append(np.mean(selected[:,:,0].sum(axis=1)/selected[:,:,1].sum(axis=1)))
                return means[0]-means[1]
            task_draws=[];crossed=[]
            for _ in range(10000):
                ti=rng.integers(0,len(keys),len(keys))
                task_draws.append(difference(np.arange(3),ti))
                crossed.append(difference(rng.integers(0,3,3),ti))
            comparisons.append(dict(domain=domain,partition=part,control=control,complete=True,
                delta=difference(np.arange(3),np.arange(len(keys))),
                paired_task_percentile95=np.quantile(task_draws,[.025,.975]).tolist(),
                crossed_seed_task_percentile95=np.quantile(crossed,[.025,.975]).tolist(),replicates=10000))
    (D/'analysis.json').write_text(json.dumps(dict(at=time.time(),rows=rows,comparisons=comparisons,
        sources=sources,interpretation='All fixed seeds included; incomplete registered groups have no full-suite score. Claw resamples scenarios, preserving round weighting. No new paired Base comparison.'),indent=2)+'\n')
    print(json.dumps(dict(artifact=str(D/'analysis.json'),complete_groups=sum(r['complete'] for r in rows))))


if __name__=='__main__':main()
