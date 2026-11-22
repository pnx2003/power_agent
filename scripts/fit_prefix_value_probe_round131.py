"""Fixed supervised value readout with whole-task cross-fitting; no online deployment."""
from collections import defaultdict
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,brier_score_loss,log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts';BASE=ART/'learned_prefix_value_features_round131_20261016';OLD=ART/'native_prefix_value_fidelity_round130_20261016'

def save(path,d):path.write_text(json.dumps(d,indent=2)+'\n')

def ranking(records,key):
    by=defaultdict(list)
    for r in records:by[r['task']].append(r)
    pairs=[]
    for task,rows in by.items():
        if len(rows)==2 and rows[0]['future_reward']!=rows[1]['future_reward']:
            good=next(r for r in rows if r['future_reward']==1);bad=next(r for r in rows if r['future_reward']==0)
            pairs.append(dict(task=task,success_value=good[key],failure_value=bad[key],correct=good[key]>bad[key],tie=good[key]==bad[key]))
    return dict(mixed_pairs=len(pairs),correct=sum(r['correct'] for r in pairs),ties=sum(r['tie'] for r in pairs),pairs=pairs)


def main():
    global BASE
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial-diagnostic',action='store_true',help='CPU-only analysis of retained features; never label incomplete collection as complete')
    parser.add_argument('--feature-directory',type=Path,default=BASE)
    args=parser.parse_args()
    BASE=args.feature_directory
    while True:
        state_path=BASE/'state.json'
        state=json.loads(state_path.read_text()) if state_path.exists() else {}
        if args.partial_diagnostic:break
        if state.get('phase')=='error':raise RuntimeError('Feature collection failed; preserve partial outputs and inspect its log')
        if state.get('phase')=='complete':break
        time.sleep(5)
    protocol=json.loads((BASE/'protocol.json').read_text());source=json.loads(Path(protocol['source']).read_text());cases=[c for c in source['cases'] if c['eligible']]
    expected_rows=len(cases)
    if args.partial_diagnostic:
        cases=[c for c in cases if (BASE/(c['candidate_id']+'.json')).exists()]
    output=BASE/'partial_diagnostic' if args.partial_diagnostic else BASE
    output.mkdir(exist_ok=True)
    records=[json.loads((BASE/(c['candidate_id']+'.json')).read_text()) for c in cases]
    X=np.array([r['logit_features'] for r in records],dtype=float);y=np.array([r['future_reward'] for r in records],dtype=int)
    assert np.isfinite(X).all() and X.shape==(len(cases),258)
    if not args.partial_diagnostic:assert len(cases)==expected_rows==138
    native_ab=expit(X[:,0]-X[:,1]);X=X-X.mean(axis=1,keepdims=True)
    tasks=sorted(source['tasks']);task_fold={task:i%5 for i,task in enumerate(tasks)}
    folds=np.array([task_fold[r['task']] for r in records]);predictions=np.zeros(len(records));priors=np.zeros(len(records));models=[]
    for fold in range(5):
        train=folds!=fold;test=folds==fold
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,solver='lbfgs'))
        model.fit(X[train],y[train]);predictions[test]=model.predict_proba(X[test])[:,1];priors[test]=y[train].mean()
        scaler=model.named_steps['standardscaler'];linear=model.named_steps['logisticregression']
        record=dict(fold=fold,row_center=True,anchor_ids=protocol['anchors'],mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=linear.coef_[0].tolist(),intercept=float(linear.intercept_[0]),training_tasks=sorted({r['task'] for i,r in enumerate(records) if train[i]}),held_out_tasks=sorted({r['task'] for i,r in enumerate(records) if test[i]}),iterations=int(linear.n_iter_[0]),C=.1)
        assert not set(record['training_tasks']).intersection(record['held_out_tasks'])
        save(output/f'value_fold{fold}.json',record);models.append(dict(fold=fold,training_rows=int(train.sum()),held_out_rows=int(test.sum()),iterations=record['iterations']))
    for i,r in enumerate(records):
        r.update(learned_value=float(predictions[i]),same_pass_AB=float(native_ab[i]),fold=int(folds[i]),fold_prior=float(priors[i]),old_AB=json.loads((OLD/(r['candidate_id']+'.json')).read_text())['value'])
        r.pop('logit_features');r.pop('critic_output_ids')
    comparisons={}
    for key in ['learned_value','same_pass_AB','old_AB','fold_prior']:
        values=np.array([r[key] for r in records]);comparisons[key]=dict(AUC=float(roc_auc_score(y,values)),Brier=float(brier_score_loss(y,values)),log_loss=float(log_loss(y,values)),within_task=ranking(records,key))
    analysis=dict(at=datetime.now(timezone.utc).isoformat(),complete=not args.partial_diagnostic,partial_diagnostic=args.partial_diagnostic,expected_rows=expected_rows,rows=len(records),tasks=len({r['task'] for r in records}),folds=models,comparisons=comparisons,
        native_vs_prefill_AB_max_difference=max(abs(r['same_pass_AB']-r['old_AB']) for r in records),records=records,
        online_deployment=False,current267_policy_unchanged=True,student_weights_updated=False,
        scope='Supervised value readout on frozen semantic logit features; all predictions are task-held-out and C fixed in advance. Historical seen benchmark; not causal value ground truth or demonstrated online improvement.',
        incomplete_collection_limitation='The outage left an ordered subset of99/138 cases; this partial diagnostic cannot stand in for the registered138-case analysis.' if args.partial_diagnostic else None)
    save(output/'crossfit_analysis.json',analysis)
    print(json.dumps(dict(rows=len(records),tasks=analysis['tasks'],comparisons={k:{'AUC':v['AUC'],'Brier':v['Brier'],'mixed_pairs':v['within_task']['mixed_pairs'],'correct':v['within_task']['correct']} for k,v in comparisons.items()},native_vs_prefill_AB_max_difference=analysis['native_vs_prefill_AB_max_difference']),indent=2))


if __name__=='__main__':main()
