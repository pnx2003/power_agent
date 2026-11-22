"""Exact conditional-pool selection ablations and task-held-out margin fitting.

Historical candidates come from different policies. These calculations compare
selectors; they do not establish sampling of a full-trajectory RL distribution.
"""
from collections import defaultdict
from datetime import datetime,timezone
from itertools import permutations
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts.summarize_historical_validation_round112 import paired_summary
BASE=ROOT/'artifacts/historical_selection_round108_20261015'
FULL=ROOT/'artifacts/full_context_selection_round113_20261015'
OUT=ROOT/'artifacts/frozen_pool_sampling_round114_20261015'


def expbon_probabilities(scores,beta):
    # Exp-noise report-noisy-max equals uniformly permute-and-flip. Enumerate
    # the complete n<=5 law rather than adding a Monte Carlo sampling error.
    accept=np.exp(beta*(np.asarray(scores)-max(scores)))
    result=np.zeros(len(scores))
    for order in permutations(range(len(scores))):
        remaining=1.
        for i in order:
            result[i]+=remaining*accept[i]/math.factorial(len(scores))
            remaining*=1-accept[i]
    return result


def main():
    OUT.mkdir(exist_ok=False)
    labels={r['candidate_id']:r for r in json.loads((BASE/'analysis_labels.json').read_text())['records']}
    scores={f.stem:json.loads(f.read_text())['score'] for f in (BASE/'scores/point_direct').glob('*.json')}
    scores.update({f.stem:json.loads(f.read_text())['score'] for f in (FULL/'scores').glob('*.json')})
    paired=json.loads((BASE/'analysis_pairs.json').read_text())['pairs']
    pools=defaultdict(dict)
    for k,r in labels.items():pools[r['task']][r['cohort']+'_'+r['arm']]=k
    panels={cohort:[dict(task=p['task'],ids=[p['base'],p['method']]) for p in paired if p['cohort']==cohort]
            for cohort in ('r90','r95')}
    for name,keys in [
        ('four_existing',['r90_base80k','r90_full_semantic80k','r95_base80k','r95_full_semantic80k']),
        ('five_development',['r90_base80k','r90_full_semantic80k','r106_experience_prompt','r106_task_best2','r106_delivery_check'])]:
        panels[name]=[dict(task=t,ids=[v[k] for k in keys]) for t,v in pools.items() if all(k in v for k in keys)]
    grid=[0.,.5,1.,2.,4.,8.,16.,64.]
    thresholds=[0.,.01,.025,.05,.1,.2,.4,.8,float('inf')]
    protocol=dict(registered_at=datetime.now(timezone.utc).isoformat(),score_source='Expanded-context point classifier',
        beta_grid=grid,margin_grid=[x if math.isfinite(x) else 'never_switch' for x in thresholds],
        algorithms=['argmax','softmax','exponential_noise','reference90_softmax','task_crossfit_margin'],
        selection_ties='reference first; threshold training ties choose the larger/more conservative threshold',
        crossfit='5 folds grouped by task across both historical cohorts; aliases grouped together',
        target_scope='Exact law conditional on a finite heterogeneous candidate pool, not full-policy Gibbs or an IID pool.',
        tuning_scope='Margin fitted on other tasks using their historical grades; evaluation-task grades excluded.',
        posthoc_scope='This analysis follows inspection of earlier score failures; exploratory, not an untouched confirmation.')
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n')
    results={}
    for name,rows in panels.items():
        panel=dict(tasks=len(rows),base_successes=sum(labels[r['ids'][0]]['reward'] for r in rows),
                   oracle_successes=sum(max(labels[i]['reward'] for i in r['ids']) for r in rows),curves=[])
        for algorithm in ['argmax','softmax','exponential_noise','reference90_softmax']:
            for beta in ([None] if algorithm=='argmax' else grid):
                expected=[]
                for r in rows:
                    x=np.array([scores[i] for i in r['ids']]);y=np.array([labels[i]['reward'] for i in r['ids']])
                    if algorithm=='argmax':prob=np.eye(len(x))[int(np.argmax(x))]
                    elif algorithm=='exponential_noise':prob=expbon_probabilities(x,beta)
                    else:
                        weight=np.exp(beta*(x-x.max()))
                        if algorithm=='reference90_softmax':
                            weight*=np.array([.9]+[.1/(len(x)-1)]*(len(x)-1))
                        prob=weight/weight.sum()
                    assert np.isclose(prob.sum(),1.) and np.all(prob>=0)
                    expected.append(float(prob@y))
                panel['curves'].append(dict(algorithm=algorithm,beta=beta,expected_successes=sum(expected),
                                            gain_over_base=sum(expected)-panel['base_successes']))
        results[name]=panel
    def canonical(t):return {'break-filter-js-from-html':'filter-js-from-html'}.get(t,t)
    groups=sorted({canonical(p['task']) for p in paired})
    folds=[set(groups[i::5]) for i in range(5)]
    predictions=[];fitted=[]
    def reward(row,threshold):
        b,m=row['base'],row['method']
        chosen=m if scores[m]-scores[b]>threshold else b
        return labels[chosen]['reward'],chosen
    for fold,held in enumerate(folds):
        train=[p for p in paired if canonical(p['task']) not in held]
        test=[p for p in paired if canonical(p['task']) in held]
        assert not {canonical(p['task']) for p in train}&{canonical(p['task']) for p in test}
        gains=[]
        for threshold in thresholds:
            by_task=defaultdict(list)
            for p in train:by_task[canonical(p['task'])].append(reward(p,threshold)[0]-labels[p['base']]['reward'])
            gains.append(float(np.mean([np.mean(v) for v in by_task.values()])))
        best=max(range(len(thresholds)),key=lambda i:(gains[i],thresholds[i]))
        threshold=thresholds[best]
        fitted.append(dict(fold=fold,held_out_tasks=sorted(held),train_pairs=len(train),test_pairs=len(test),
                           threshold=threshold if math.isfinite(threshold) else 'never_switch',train_gain=gains[best]))
        for p in test:
            value,chosen=reward(p,threshold)
            predictions.append(dict(pair_id=p['pair_id'],task=p['task'],cohort=p['cohort'],fold=fold,
                                    selected=chosen,reward=value,base_reward=labels[p['base']]['reward']))
    cv={}
    for cohort in ('r90','r95'):
        rows=[r for r in predictions if r['cohort']==cohort]
        cv[cohort]=paired_summary([r['reward'] for r in rows],[r['base_reward'] for r in rows])
    output=dict(protocol=protocol,conditional_pool_sampling=results,task_crossfit_margin=cv,folds=fitted,
                predictions=predictions,new_model_calls=0,GPU_calls=0,
                fixed_grid_not_best_test_choice=True)
    (OUT/'results.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    for name,d in results.items():
        print(name,'base',d['base_successes'],'oracle',d['oracle_successes'])
        for r in d['curves']:
            if r['beta'] in (None,2.,8.,64.):print(r)
    print('CROSSFIT',json.dumps(cv,ensure_ascii=False));print('THRESHOLDS',[r['threshold'] for r in fitted])


if __name__=='__main__':main()
