"""Learn a terminal outcome score from external public agent trajectories.

Train on 9B trajectories, predict local 35B trajectories with entire tasks held
out. Local grades are evaluation labels only, never training targets.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

ROOT=Path('/cpfs01/pnx/power_agent')
BASE=ROOT/'artifacts/historical_selection_round108_20261015'
OUT=ROOT/'artifacts/cross_model_terminal_value_round110_20261015'


def write(name,d):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')


def group(task):
    return {'break-filter-js-from-html':'filter-js-from-html'}.get(task,task)


def external(row):
    messages=json.loads(Path(row['source']).read_text())
    instruction=next(m.get('content','') for m in messages if m.get('role')=='user')
    evidence=[]
    for m in messages:
        if m.get('role')=='assistant':
            for call in m.get('tool_calls') or []:
                evidence.append('COMMAND '+str(call.get('function',{}).get('arguments','')))
        if m.get('role')=='tool':
            evidence.append('OBSERVED '+str(m.get('content','')))
    return dict(task=group(row['task']),label=int(row['reward']),instruction=instruction,
                evidence='\n'.join(evidence),model=row['model'])


def local(row):
    public=json.loads((BASE/'public_candidates'/(row['candidate_id']+'.json')).read_text())
    raw=json.loads((Path(row['outcome']).parent/'agent/trajectory.json').read_text())
    evidence=[]
    for s in raw['steps']:
        if s['source']=='user':continue
        for call in s.get('tool_calls',[]):
            evidence.append('COMMAND '+json.dumps(call.get('arguments',{}),ensure_ascii=False))
        observation=s.get('observation') or {}
        if isinstance(observation,dict):
            evidence.extend('OBSERVED '+r.get('content','') for r in observation.get('results',[]))
    return dict(candidate_id=row['candidate_id'],task=group(row['task']),instruction=public['instruction'],
                evidence='\n'.join(evidence))


def score_metrics(rows,labels,scores):
    out={}
    for cohort in ('r90','r95','r106','all'):
        keys=[k for k,r in labels.items() if cohort=='all' or r['cohort']==cohort]
        y=[labels[k]['reward'] for k in keys];p=[scores[k] for k in keys]
        out[cohort]=dict(records=len(keys),AUC=float(roc_auc_score(y,p)) if len(set(y))==2 else None)
    pairs=json.loads((BASE/'analysis_pairs.json').read_text())['pairs']
    for cohort in ('r90','r95'):
        candidates=[p for p in pairs if p['cohort']==cohort]
        chosen=[];wins=losses=correct=mixed=0
        for p in candidates:
            b,m=p['base'],p['method']
            selected=m if scores[m]>scores[b] else b
            r,rb,rm=labels[selected]['reward'],labels[b]['reward'],labels[m]['reward']
            wins+=r>rb;losses+=r<rb;mixed+=rb!=rm;correct+=int(r==1 and rb!=rm)
            chosen.append(dict(pair_id=p['pair_id'],selected=selected,reward=r,base_reward=rb,
                               base_score=scores[b],method_score=scores[m]))
        out[cohort].update(pairs=len(candidates),selected_successes=sum(r['reward'] for r in chosen),
                           base_successes=sum(r['base_reward'] for r in chosen),
                           wins_vs_base=wins,losses_vs_base=losses,
                           discordant_pairs=mixed,discordant_correct=correct,pair_selections=chosen)
    return out


def main():
    if (OUT/'results.json').exists():raise RuntimeError('Preserve existing validation.')
    source=json.loads((ROOT/'artifacts/public_tmax_sampling_20261011/summary.json').read_text())
    ext_rows=[r for r in source['trajectories'] if r['reward'] in (0,1)]
    local_labels={r['candidate_id']:r for r in json.loads((BASE/'analysis_labels.json').read_text())['records']}
    with ThreadPoolExecutor(max_workers=8) as pool:
        train_records=list(pool.map(external,ext_rows))
        test_records=list(pool.map(local,local_labels.values()))
    all_tasks=np.unique([r['task'] for r in train_records+test_records])
    rng=np.random.RandomState(202610110)
    order=all_tasks[rng.permutation(len(all_tasks))]
    fold_tasks=[set(order[i::5]) for i in range(5)]
    write('protocol.json',dict(registered_at=datetime.now(timezone.utc).isoformat(),
        external_records=len(train_records),local_records=len(test_records),
        external_models=dict(Counter(r['model'] for r in train_records)),
        task_groups=len(all_tasks),fold_tasks=[sorted(f) for f in fold_tasks],
        aliases={'break-filter-js-from-html':'filter-js-from-html'},
        variants=['instruction_only','instruction_and_execution'],
        training_features='Original instruction and executed commands/public tool returns only; no assistant reasoning or completion claims.',
        local_grades_used_for_training=False,local_policy_weights_modified=False,
        whole_task_holdout=True,hyperparameter_tuning=False,
        model='char_wb TF-IDF 3-5 grams, max 50000, min_df 2; logistic C=1 class_weight=balanced',
        limits=['External models are 9B, evaluation is local 35B.',
                'External benchmark version is 2.0, local is 2.1.',
                'This is final-outcome scoring, not a calibrated action Q or exact RL target.']))
    result={}
    for variant in ('instruction_only','instruction_and_execution'):
        scores={}
        for held in fold_tasks:
            train=[r for r in train_records if r['task'] not in held]
            test=[r for r in test_records if r['task'] in held]
            if not test:continue
            assert not {r['task'] for r in train} & {r['task'] for r in test}
            def text(r):
                return ('TASK '+r['instruction']+ ('\n'+r['evidence'] if variant.endswith('execution') else ''))
            fitted=make_pipeline(TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),
                                    min_df=2,max_features=50000,sublinear_tf=True),
                                 LogisticRegression(C=1.,class_weight='balanced',solver='liblinear',max_iter=1000))
            fitted.fit([text(r) for r in train],[r['label'] for r in train])
            values=fitted.predict_proba([text(r) for r in test])[:,1]
            scores.update({r['candidate_id']:float(s) for r,s in zip(test,values)})
            print(json.dumps(dict(variant=variant,heldout_tasks=len(held),train=len(train),predicted=len(scores))),flush=True)
        assert set(scores)==set(local_labels)
        write(variant+'_scores.json',scores)
        result[variant]=score_metrics(test_records,local_labels,scores)
        write('progress.json',dict(completed_variants=list(result)))
    result.update(finished_at=datetime.now(timezone.utc).isoformat(),Qwen_calls=0,GPU_calls=0,
                  claim='Task-held-out transfer diagnosis, not fresh benchmark improvement or causal action-value learning.')
    write('results.json',result)
    print(json.dumps({v:{c:{k:x for k,x in d.items() if k!='pair_selections'} for c,d in result[v].items()}
                      for v in ('instruction_only','instruction_and_execution')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
