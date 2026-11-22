"""Task-held-out auxiliary value baselines from observed public recovery labels.

Only original instruction, past feedback and the proposed action are features.
The observed next output and all later outcomes are excluded from features.
"""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline

ROOT = Path('/cpfs01/pnx/power_agent')
OUT = ROOT / 'artifacts/public_recovery_value_round109_20261015'
DATA = ROOT / 'artifacts/public_progress_training_data_round76_20261013.json'


def write(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def model():
    return make_pipeline(TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),
                                        min_df=2,max_features=50000,sublinear_tf=True),
                         LogisticRegression(C=1.,class_weight='balanced',solver='liblinear',max_iter=1000))


def metrics(labels, scores, groups):
    labels,scores,groups=np.asarray(labels),np.asarray(scores),np.asarray(groups)
    if not len(labels):return None
    mixed=[]
    for task in np.unique(groups):
        index=groups==task
        p,n=scores[index & (labels==1)],scores[index & (labels==0)]
        if len(p) and len(n):
            mixed.append(float(np.mean((p[:,None]>n[None,:])+.5*(p[:,None]==n[None,:]))))
    return dict(records=len(labels),tasks=len(np.unique(groups)),positives=int(labels.sum()),
                negatives=int((labels==0).sum()),AUC=float(roc_auc_score(labels,scores)) if len(np.unique(labels))==2 else None,
                balanced_accuracy_at_half=float(balanced_accuracy_score(labels,scores>=.5)),
                Brier=float(brier_score_loss(labels,scores)),mixed_tasks=len(mixed),
                macro_within_task_AUC=float(np.mean(mixed)) if mixed else None)


def main():
    if (OUT/'results.json').exists():
        raise RuntimeError('Preserve the fitted evaluation; inspect results instead of silently refitting.')
    records=[r for r in json.loads(DATA.read_text())['records'] if r.get('rerun_verified') is not None]
    reference=json.loads((ROOT/'data/terminal_training_trajectories_20261005/reference_index.json').read_text())['records']
    instructions={r['task_name']:r['instruction'] for r in reference}
    texts={variant:[] for variant in ('state_only','state_and_action')}
    for r in records:
        before='ORIGINAL TASK:\n'+instructions.get(r['task'],'')+'\nPAST PUBLIC FEEDBACK:\n'+r['before']
        texts['state_only'].append(before)
        texts['state_and_action'].append(before+'\nPROPOSED FULL ACTION:\n'+r['full_action'])
    labels=np.array([int(r['rerun_verified']) for r in records])
    groups=np.array([r['task'] for r in records])
    old_protocol=json.loads((ROOT/'artifacts/qwen35_public_rerun_scorer_protocol_round99_20261014.json').read_text())
    test=np.array(old_protocol['held_out_record_indices'])
    held_out=set(groups[test])
    train=np.array([i for i,g in enumerate(groups) if g not in held_out])
    assert not set(groups[train]) & set(groups[test])
    old_scores=json.loads((ROOT/'artifacts/qwen35_public_rerun_scorer_evaluation_round99_20261014.json').read_text())['result_records']
    common=np.array([r['record_index'] for r in old_scores])
    tasks=np.unique(groups)
    rng=np.random.RandomState(202610109)
    permuted=tasks[rng.permutation(len(tasks))]
    folds=[set(permuted[i::5]) for i in range(5)]
    write('protocol.json',dict(registered_at=datetime.now(timezone.utc).isoformat(),source=str(DATA),
        total_records=len(records),total_tasks=len(tasks),labels=dict(Counter(str(v) for v in labels)),
        variants=list(texts),fixed_hyperparameters=dict(C=1.,class_weight='balanced',analyzer='char_wb',
            ngrams=[3,5],max_features=50000,min_df=2),
        excluded_features=['after','after_errors','next_feedback_absent','no_recur_three_steps',
                           'verification_message_index','rerun_verified','task identifiers'],
        old_split_train_records=len(train),old_split_test_records=len(test),old_split_common_records=len(common),
        crossfit_folds=[sorted(f) for f in folds],fold_seed=202610109,
        score_semantics='Forecast of a later public rerun, not immediate causal Q or whole-task success.',
        label_bias='Public source trajectories were selected successful overall; local recovery labels still include failures.',
        model_kind='Small supervised auxiliary value baseline; Qwen policy unchanged; no GPU or VM requests.',
        hyperparameters_selected_using_held_out_results=False))
    results=dict(variants={},old_scorer_common=metrics(labels[common],[r['B'] for r in old_scores],groups[common]))
    predictions=[]
    for variant,values in texts.items():
        values=np.array(values)
        fitted=model().fit(values[train],labels[train])
        old_split_scores=fitted.predict_proba(values[test])[:,1]
        lookup=dict(zip(test,old_split_scores))
        results['variants'][variant]=dict(old_split_all=metrics(labels[test],old_split_scores,groups[test]),
            old_split_common=metrics(labels[common],[lookup[i] for i in common],groups[common]))
        joblib.dump(fitted,OUT/(variant+'_train_only.joblib'))
        crossfit=np.full(len(labels),np.nan)
        for fold,held in enumerate(folds):
            te=np.array([i for i,g in enumerate(groups) if g in held])
            tr=np.array([i for i,g in enumerate(groups) if g not in held])
            assert not set(groups[tr]) & set(groups[te])
            fitted=model().fit(values[tr],labels[tr])
            crossfit[te]=fitted.predict_proba(values[te])[:,1]
        assert np.all(np.isfinite(crossfit))
        results['variants'][variant]['five_fold_task_crossfit']=metrics(labels,crossfit,groups)
        for i,r in enumerate(records):
            predictions.append(dict(variant=variant,record_index=i,task=r['task'],label=int(labels[i]),
                                    crossfit_score=float(crossfit[i]),old_split_score=float(lookup[i]) if i in lookup else None))
    results.update(finished_at=datetime.now(timezone.utc).isoformat(),model_calls=0,GPU_calls=0,
                   policy_weights_modified=False,benchmark_gain_claim=False,
                   interpretation='Compare added-action information against state-only difficulty; do not infer online improvement from global AUC alone.')
    write('predictions.json',dict(records=predictions))
    write('results.json',results)
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
