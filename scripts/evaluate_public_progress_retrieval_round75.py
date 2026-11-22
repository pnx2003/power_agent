"""Task-held-out retrieval checks whether action prefixes add observable signal."""
from collections import Counter
import argparse
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score,balanced_accuracy_score,brier_score_loss
from sklearn.model_selection import GroupShuffleSplit
from power_agent.public_repair_memory_round71 import error_entities,error_classes


def representation(record,mode):
    state=record['before'].lower();action=record['action_prefix'].replace('\\n','\n').lower()
    entities=error_entities(record['before'])
    for entity in sorted(entities,key=len,reverse=True):
        state=state.replace(entity.lower(),' error_entity ')
        action=action.replace(entity.lower(),' error_entity ')
    state_terms=re.findall(r'[a-z_][a-z0-9_.-]*',state)
    action_terms=re.findall(r'[a-z_][a-z0-9_.-]*',action)
    errors=record['before_errors']
    if mode=='state':return ' '.join('s_'+w for w in state_terms)
    if mode=='action':return ' '.join('a_'+w for w in action_terms)
    # Explicit error-class/action interactions; an additive bag alone cannot
    # distinguish an operation's different roles in different error states.
    interactions=['pair_'+e+'_'+w for e in errors for w in action_terms[:40]]
    return ' '.join(['s_'+w for w in state_terms]+['a_'+w for w in action_terms]+interactions)


def select_independent_neighbors(sims,groups):
    selected=[];seen=set()
    for i in np.argsort(sims)[::-1]:
        if sims[i]<=0:break
        if groups[i]in seen:continue
        selected.append(i);seen.add(groups[i])
        if len(selected)==5:break
    return np.array(selected,dtype=int)


def main(all_success_attempts=False):
    tag='round76'if all_success_attempts else'round75'
    data=json.loads((ROOT/'artifacts'/f'public_progress_training_data_{tag}_20261013.json').read_text())
    results={};models={}
    for target in ('next_feedback_absent','no_recur_three_steps','rerun_verified'):
        records=[r for r in data['records']if r[target]is not None]
        groups=np.array([r['task']for r in records]);labels=np.array([r[target]for r in records])
        train,test=next(GroupShuffleSplit(n_splits=1,test_size=.3,random_state=20261075).split(records,labels,groups))
        train_groups=set(groups[train]);test_groups=set(groups[test]);assert not train_groups.intersection(test_groups)
        partition=dict(train_rows=len(train),test_rows=len(test),train_tasks=len(train_groups),test_tasks=len(test_groups),
            train_labels=dict(Counter(str(x)for x in labels[train])),test_labels=dict(Counter(str(x)for x in labels[test])))
        res=dict(partition=partition,modes={},constant_positive_accuracy=float(labels[test].mean()))
        for mode in ('state','action','joint'):
            texts=[representation(r,mode)for r in records]
            vectorizer=TfidfVectorizer(min_df=2,ngram_range=(1,2),sublinear_tf=True,max_features=20000)
            X=vectorizer.fit_transform([texts[i]for i in train]);T=vectorizer.transform([texts[i]for i in test])
            train_classes=[set(records[i]['before_errors'])for i in train]
            def predict(record,text):
                sims=(vectorizer.transform([text])@X.T).toarray()[0]
                allowed=np.array([bool(set(record['before_errors']).intersection(c))for c in train_classes])
                sims[~allowed]=0
                selected=(select_independent_neighbors(sims,groups[train])if all_success_attempts else np.argsort(sims)[-5:]);weights=sims[selected]
                if weights.sum()==0:return float(labels[train].mean())
                return float(np.dot(weights,labels[train][selected])/weights.sum())
            scores=np.array([predict(records[i],texts[i])for i in test])
            res['modes'][mode]=dict(AUC=float(roc_auc_score(labels[test],scores))if len(set(labels[test]))==2 else None,
                balanced_accuracy=float(balanced_accuracy_score(labels[test],scores>=.5)),
                Brier=float(brier_score_loss(labels[test],scores)),score_std=float(scores.std()))
            if target=='rerun_verified':models[mode]=(predict,vectorizer,X,train_classes,labels[train].copy(),records,train.copy(),groups[train].copy())
        results[target]=res
    # Evaluate the final joint rerun model on independently executed public
    # micro-state observations. Candidate counterfactual success is NOT labelled
    # from the original trajectory; this is a separate lexical mechanism check.
    micro=json.loads((ROOT/'artifacts/grounded_recovery_mechanism_round73_20261013.json').read_text())
    predict,vectorizer,X,train_classes,training_labels,records,train,training_groups=models['joint']
    mechanism=[]
    for check in micro['checks']:
        feedback=check['feedback'];scores=[]
        for action in check['actions']:
            record=dict(before=feedback,action_prefix=action,before_errors=sorted(error_classes(feedback)))
            # Reimplement prediction with the stored strict rerun training split,
            # rather than relying on a closure over another target's loop state.
            sim=(vectorizer.transform([representation(record,'joint')])@X.T).toarray()[0]
            sim[np.array([not set(record['before_errors']).intersection(c)for c in train_classes])]=0
            ids=(select_independent_neighbors(sim,training_groups)if all_success_attempts else np.argsort(sim)[-5:]);weights=sim[ids]
            scores.append(float(np.dot(weights,training_labels[ids])/weights.sum())if weights.sum()else float(training_labels.mean()))
        mechanism.append(dict(state=check['state'],actions=check['actions'],scores=scores,
            desired_edit_ranks_first=scores[0]>max(scores[1:])))
    report=dict(results=results,mechanism=mechanism,
        mechanism_passed=all(r['desired_edit_ranks_first']for r in mechanism),
        task_labels_used=False,source='Independent author-success training public observations.',
        fixed_split_seed=20261075,task_group_split=True,online_model_calls=0,
        independent_neighbor_tasks=all_success_attempts,
        next_feedback_forecast_is_not_action_value=True,
        scope='Offline forecast and independent public mechanism gate; no TB2.1 task-success proof.')
    (ROOT/'artifacts'/f'public_progress_retrieval_evaluation_{tag}_20261013.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--all-success-attempts',action='store_true');args=parser.parse_args();main(args.all_success_attempts)
