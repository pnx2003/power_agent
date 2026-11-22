"""Whole-task-held-out terminal ranking from within-task external contrasts.

This exploratory study uses only existing public trajectories. It neither calls
Qwen nor estimates calibrated action Q or a complete RL target distribution.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts.fit_cross_model_terminal_value_round110 import external,local,score_metrics
BASE=ROOT/'artifacts/historical_selection_round108_20261015'
OUT=ROOT/'artifacts/conditional_terminal_ranking_round122_20261015'
VARIANTS=['execution_classifier_all_tasks','execution_classifier_task_balanced_mixed',
          'within_task_pairwise_ranker']


def write(name,value):
    path=OUT/name;tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def main():
    OUT.mkdir(exist_ok=False)
    started=time.monotonic()
    source=json.loads((ROOT/'artifacts/public_tmax_sampling_20261011/summary.json').read_text())
    rows=[r for r in source['trajectories'] if r['reward'] in (0,1)]
    labels={r['candidate_id']:r for r in json.loads((BASE/'analysis_labels.json').read_text())['records']}
    previous=json.loads((ROOT/'artifacts/cross_model_terminal_value_round110_20261015/protocol.json').read_text())
    folds=[set(f) for f in previous['fold_tasks']]
    write('protocol.json',dict(registered_at=datetime.now(timezone.utc).isoformat(),
        external_records=len(rows),local_records=len(labels),fold_tasks=previous['fold_tasks'],
        fold_assignment='Reuse round110 exactly; no new model seed or fold search.',
        variants=VARIANTS,features='Executed commands and public tool returns only; no task instruction, assistant reasoning or claims.',
        vectorizer='External training fold only; char_wb 3-5 grams, min_df=2, max_features=50000, sublinear_tf.',
        hyperparameters=dict(C=1.,solver='liblinear',max_iter=1000),
        pairwise='All success/failure pairs within the same training task; both orientations; no intercept.',
        weighting='Mixed-task classifier and pairwise objective each give every mixed task equal total weight. Total weight equals the full training-fold record count.',
        tuning='No local labels or held-out scores used to fit parameters or select hyperparameters.',
        adaptation='Proposed after seeing global-AUC versus within-task selection mismatch; exploratory, not untouched confirmation.',
        limits=['Terminal trajectory rank, not causal action value or calibrated success probability.',
                'External 9B/benchmark2.0 to local35B/benchmark2.1 transfer.',
                'Only mixed-outcome external tasks provide pairwise supervision.'],
        new_model_calls=0,GPU_calls=0))
    with ThreadPoolExecutor(max_workers=8) as pool:
        external_records=list(pool.map(external,rows))
        local_records=list(pool.map(local,labels.values()))
    scores={v:{} for v in VARIANTS};fold_info=[]
    for fold,held in enumerate(folds):
        train=[r for r in external_records if r['task'] not in held]
        test=[r for r in local_records if r['task'] in held]
        assert not {r['task'] for r in train}&{r['task'] for r in test}
        vectorizer=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,
                                   max_features=50000,sublinear_tf=True)
        x=vectorizer.fit_transform([r['evidence'] for r in train])
        xt=vectorizer.transform([r['evidence'] for r in test])
        y=np.array([r['label'] for r in train])
        groups=defaultdict(lambda:{0:[],1:[]})
        for i,r in enumerate(train):groups[r['task']][r['label']].append(i)
        mixed={t:g for t,g in groups.items() if g[0] and g[1]}
        assert mixed
        fitted=LogisticRegression(C=1.,class_weight='balanced',solver='liblinear',max_iter=1000).fit(x,y)
        models={VARIANTS[0]:fitted}
        ids=[];weights=[];positive=[];negative=[];pair_weights=[]
        for task,g in sorted(mixed.items()):
            for label in (0,1):
                ids.extend(g[label]);weights.extend([len(train)/(2*len(mixed)*len(g[label]))]*len(g[label]))
            for p in g[1]:
                for n in g[0]:
                    positive.append(p);negative.append(n)
                    pair_weights.append(len(train)/(2*len(mixed)*len(g[1])*len(g[0])))
        assert np.isclose(sum(weights),len(train)) and np.isclose(2*sum(pair_weights),len(train))
        models[VARIANTS[1]]=LogisticRegression(C=1.,solver='liblinear',max_iter=1000).fit(
            x[ids],y[ids],sample_weight=weights)
        delta=x[positive]-x[negative]
        xp=sparse.vstack([delta,-delta],format='csr')
        yp=np.r_[np.ones(len(positive)),np.zeros(len(positive))]
        models[VARIANTS[2]]=LogisticRegression(C=1.,fit_intercept=False,solver='liblinear',max_iter=1000).fit(
            xp,yp,sample_weight=np.r_[pair_weights,pair_weights])
        for name,model in models.items():
            values=model.decision_function(xt)
            assert np.all(np.isfinite(values))
            scores[name].update({r['candidate_id']:float(s) for r,s in zip(test,values)})
        joblib.dump(dict(vectorizer=vectorizer,models=models,held_tasks=sorted(held)),OUT/f'fold_{fold}.joblib')
        fold_info.append(dict(fold=fold,train_records=len(train),mixed_training_tasks=len(mixed),
                              unordered_success_failure_pairs=len(positive),test_records=len(test)))
        write('progress.json',dict(folds=fold_info,elapsed_seconds=time.monotonic()-started))
        print(json.dumps(fold_info[-1]),flush=True)
    result=dict(variants={},folds=fold_info,model_calls=0,GPU_calls=0,
                scores_are_calibrated_success_probabilities=False,local_policy_weights_modified=False,
                scope='Exploratory task-held-out retrospective selector; no fresh online benefit claim.')
    for name,values in scores.items():
        assert set(values)==set(labels)
        write(name+'_scores.json',values)
        result['variants'][name]=score_metrics(local_records,labels,values)
    result.update(finished_at=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
    write('results.json',result)
    for name,panels in result['variants'].items():
        print(name,{c:{k:panels[c][k] for k in ['selected_successes','base_successes','wins_vs_base','losses_vs_base']}
                    for c in ['r90','r95']},flush=True)


def analyze():
    from scripts.summarize_historical_validation_round112 import paired_summary
    from scripts.fit_cross_model_terminal_value_round110 import group
    raw=json.loads((OUT/'results.json').read_text())
    labels={r['candidate_id']:r for r in json.loads((BASE/'analysis_labels.json').read_text())['records']}
    tasks=defaultdict(list)
    for key,row in labels.items():tasks[group(row['task'])].append(key)
    out=dict(source=str(OUT/'results.json'),variants={},folds=raw['folds'],
             CPU_elapsed_seconds=raw['elapsed_seconds'],new_model_calls=0,GPU_calls=0,
             scope=raw['scope'],scores_are_calibrated_success_probabilities=False)
    for name,panels in raw['variants'].items():
        scores=json.loads((OUT/(name+'_scores.json')).read_text());within=[]
        for task,keys in tasks.items():
            positive=[scores[k] for k in keys if labels[k]['reward']==1]
            negative=[scores[k] for k in keys if labels[k]['reward']==0]
            if positive and negative:
                p,n=np.array(positive),np.array(negative)
                within.append(dict(task=task,AUC=float(np.mean((p[:,None]>n[None,:])+.5*(p[:,None]==n[None,:])))))
        result=dict(across_trajectory_AUC=panels['all']['AUC'],
                    macro_within_task_AUC=float(np.mean([r['AUC'] for r in within])),
                    mixed_local_tasks=len(within),within_task=within,cohorts={})
        for cohort in ['r90','r95']:
            pairs=panels[cohort]['pair_selections']
            result['cohorts'][cohort]=paired_summary([p['reward'] for p in pairs],[p['base_reward'] for p in pairs])
        out['variants'][name]=result
    write('analysis.json',out)
    print(json.dumps({n:{k:v for k,v in r.items() if k!='within_task'} for n,r in out['variants'].items()},indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['fit','analyze'],nargs='?',default='fit')
    args=parser.parse_args()
    if args.action=='fit':main()
    analyze()
