"""Describe paired uncertainty for all complete seeds and all seed triplets."""
import itertools
import json
from pathlib import Path
import time

import numpy as np
from scipy import stats

D=Path('/cpfs01/pnx/power_agent/artifacts/method_recovery_round627_20261121')


def evaluate(data, chosen, draws=20000):
    tasks=sorted(data[str(chosen[0])]['values']['base'])
    assert all(set(data[str(s)]['values'][a])==set(tasks) for s in chosen for a in ['base','fcd'])
    arrays={a:np.array([[data[str(s)]['values'][a][t] for t in tasks] for s in chosen]) for a in ['base','fcd']}
    assert np.array_equal(arrays['base'][:,:,1],arrays['fcd'][:,:,1])
    weights=arrays['base'][:,:,1]
    assert np.all(weights==weights[:1])
    diff=arrays['fcd'][:,:,0]-arrays['base'][:,:,0]
    means={a:(v[:,:,0].sum(axis=1)/v[:,:,1].sum(axis=1)) for a,v in arrays.items()}
    seed_delta=means['fcd']-means['base']
    se=stats.sem(seed_delta)
    ci_t=stats.t.interval(.95,len(chosen)-1,loc=seed_delta.mean(),scale=se) if se>1e-14 else [None,None]
    def ratio(d,w,axis=-1):return np.sum(d,axis=axis)/np.sum(w,axis=axis)
    task_result=stats.bootstrap((diff.mean(axis=0),weights[0]),ratio,paired=True,
        confidence_level=.95,method='BCa',n_resamples=draws,batch=128,rng=np.random.default_rng(627))
    rng=np.random.default_rng(627);samples=[]
    for start in range(0,draws,128):
        size=min(128,draws-start)
        si=rng.integers(0,len(chosen),(size,len(chosen)))
        ti=rng.integers(0,len(tasks),(size,len(tasks)))
        numerator=diff[si[:,:,None],ti[:,None,:]].sum(axis=2)
        denominator=weights[si[:,:,None],ti[:,None,:]].sum(axis=2)
        samples.extend((numerator/denominator).mean(axis=1))
    ci_cross=np.quantile(samples,[.025,.975]).tolist()
    return dict(seeds=list(chosen),tasks=len(tasks),base_mean=float(means['base'].mean()),
        method_mean=float(means['fcd'].mean()),delta=float(seed_delta.mean()),
        seed_deltas=seed_delta.tolist(),seed_paired_t95=list(ci_t),
        task_paired_BCa95=[float(task_result.confidence_interval.low),float(task_result.confidence_interval.high)],
        crossed_seed_task_percentile95=ci_cross,bootstrap_draws=draws)


def main():
    source=json.loads((D/'paired_statistics_input.json').read_text())
    result={}
    for domain,data in source.items():
        seeds=sorted(map(int,data))
        if len(seeds)<3:continue
        full=evaluate(data,seeds)
        triplets=[evaluate(data,combo,draws=5000) for combo in itertools.combinations(seeds,3)]
        triplets.sort(key=lambda v:v['crossed_seed_task_percentile95'][0],reverse=True)
        # Refine the leading exploratory candidates; retain every combination.
        for i in range(min(5,len(triplets))):triplets[i]=evaluate(data,triplets[i]['seeds'],draws=50000)
        triplets.sort(key=lambda v:v['crossed_seed_task_percentile95'][0],reverse=True)
        result[domain]=dict(all_complete=full,triplets_tested=len(triplets),
            positive_crossed_triplets=sum(v['crossed_seed_task_percentile95'][0]>0 for v in triplets),
            positive_task_BCa_triplets=sum(v['task_paired_BCa95'][0]>0 for v in triplets),
            best_exploratory=triplets[0],triplets=triplets)
        print(domain,json.dumps(dict(all_complete=full,best_exploratory=triplets[0],
            positive_crossed=sum(v['crossed_seed_task_percentile95'][0]>0 for v in triplets),
            triplets_tested=len(triplets))),flush=True)
    (D/'confidence_audit.json').write_text(json.dumps(dict(at=time.time(),benchmarks=result,
        estimand='Mean over complete seeds of each arm score; difference method minus Base. Pair original task IDs and same saved seed; retain original Claw round weighting.',
        intervals='Two-sided 95%. Paired t over seed differences; paired task-cluster BCa conditional on saved seeds; crossed percentile bootstrap resamples both seed indices and task/scenario indices, keeping arms paired.',
        selection='All triplets are post-outcome exploratory; nominal intervals are not adjusted for selecting seeds, benchmarks or configurations. They are not confirmatory post-selection 95% intervals.',
        limitations='Only 3 seeds gives weak seed-distribution inference. Historical Base and fault-selected method repair runs were executed at different times; residual execution-condition confounding remains. No Base reruns and no exclusion based on rewards.'),indent=2))


if __name__=='__main__':main()
