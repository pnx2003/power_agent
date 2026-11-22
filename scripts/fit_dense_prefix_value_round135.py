"""Whole-task out-of-fold learned value, with trajectory-balanced training."""
from collections import Counter,defaultdict
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,brier_score_loss,log_loss
from sklearn.preprocessing import StandardScaler

ROOT=Path('/cpfs01/pnx/power_agent');DEST=ROOT/'artifacts/dense_prefix_value_round135_20261016'

def save(path,data):path.write_text(json.dumps(data,indent=2)+'\n')

def fit_head(X,y,weights,mask):
    selected=weights[mask]/weights[mask].mean()
    scaler=StandardScaler().fit(X[mask],sample_weight=selected)
    model=LogisticRegression(C=.1,max_iter=1000,solver='lbfgs').fit(scaler.transform(X[mask]),y[mask],sample_weight=selected)
    return scaler,model

def fit_calibrator(logits,y,weights):
    def objective(parameters):
        slope,offset=parameters;z=slope*logits+offset;error=expit(z)-y
        loss=np.average(np.logaddexp(0,z)-y*z,weights=weights)+.001*slope*slope
        gradient=np.array([np.average(error*logits,weights=weights)+.002*slope,np.average(error,weights=weights)])
        return loss,gradient
    fit=minimize(objective,[1.,0.],jac=True,method='L-BFGS-B',bounds=[(0.,None),(None,None)])
    if not fit.success:raise RuntimeError('Nested calibration failed: '+str(fit.message))
    return dict(slope=float(fit.x[0]),offset=float(fit.x[1]),method='Monotone Platt fit on inner task-held-out logits only; fixed slope ridge .001')

def matched_positions(records,key):
    by=defaultdict(list)
    for row in records:by[row['task'],row['turn_index'],row['offset']].append(row)
    task_scores=defaultdict(list);pairs=[]
    for (task,turn,offset),rows in by.items():
        if len(rows)!=2 or rows[0]['future_reward']==rows[1]['future_reward']:continue
        good=next(r for r in rows if r['future_reward']==1);bad=next(r for r in rows if r['future_reward']==0)
        score=float(good[key]>bad[key])+.5*float(good[key]==bad[key]);task_scores[task].append(score)
        pairs.append(dict(task=task,turn_index=turn,offset=offset,success_value=good[key],failure_value=bad[key],ranking_score=score))
    return dict(matched_prefix_pairs=len(pairs),tasks=len(task_scores),correct=sum(r['ranking_score']==1 for r in pairs),ties=sum(r['ranking_score']==.5 for r in pairs),
        macro_task_accuracy=float(np.mean([np.mean(v) for v in task_scores.values()])) if task_scores else None,pairs=pairs,
        scope='Different seed states at the same task/turn/offset; correlated positions, not counterfactual returns from an identical state.')

def main():
    global DEST
    parser=argparse.ArgumentParser();parser.add_argument('--feature-directory',type=Path,default=DEST);parser.add_argument('--uncalibrated',action='store_true');args=parser.parse_args();DEST=args.feature_directory
    while True:
        state_path=DEST/'state.json';state=json.loads(state_path.read_text()) if state_path.exists() else {}
        if state.get('phase')=='error':raise RuntimeError('Dense collection failed; retain partial evidence')
        if state.get('phase')=='complete':break
        time.sleep(5)
    protocol=json.loads((DEST/'protocol.json').read_text());records=[json.loads((DEST/(c['candidate_id']+'.json')).read_text()) for c in protocol['cases']]
    X=np.array([r['logit_features'] for r in records],dtype=float);X-=X.mean(axis=1,keepdims=True);y=np.array([r['future_reward'] for r in records])
    counts=Counter(r['trajectory_id'] for r in records);weights=np.array([1/counts[r['trajectory_id']] for r in records]);weights/=weights.mean()
    task_fold={task:i%5 for i,task in enumerate(sorted(protocol['tasks']))};folds=np.array([task_fold[r['task']] for r in records]);predictions=np.zeros(len(records));raw_logits=np.zeros(len(records));priors=np.zeros(len(records));models=[]
    for fold in range(5):
        train=folds!=fold;test=folds==fold
        scaler,linear=fit_head(X,y,weights,train)
        inner_logits=np.zeros(len(records))
        for inner in ([] if args.uncalibrated else range(5)):
            if inner==fold:continue
            inner_train=train & (folds!=inner);inner_test=train & (folds==inner)
            inner_scaler,inner_linear=fit_head(X,y,weights,inner_train)
            inner_logits[inner_test]=inner_linear.decision_function(inner_scaler.transform(X[inner_test]))
        calibration=dict(slope=1.,offset=0.,method='Uncalibrated readout') if args.uncalibrated else fit_calibrator(inner_logits[train],y[train],weights[train])
        raw_logits[test]=linear.decision_function(scaler.transform(X[test]));predictions[test]=expit(calibration['slope']*raw_logits[test]+calibration['offset']);priors[test]=np.average(y[train],weights=weights[train])
        model=dict(fold=fold,row_center=True,anchor_ids=protocol['anchors'],mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=linear.coef_[0].tolist(),intercept=float(linear.intercept_[0]),C=.1,
            training_tasks=sorted({r['task'] for i,r in enumerate(records) if train[i]}),held_out_tasks=sorted({r['task'] for i,r in enumerate(records) if test[i]}),trajectory_balanced=True)
        assert not set(model['training_tasks']).intersection(model['held_out_tasks']);save(DEST/f'raw_value_fold{fold}.json',model)
        model.update(coef=(linear.coef_[0]*calibration['slope']).tolist(),intercept=float(linear.intercept_[0]*calibration['slope']+calibration['offset']),calibration=calibration)
        save(DEST/f'value_fold{fold}.json',model)
        models.append(dict(fold=fold,training_rows=int(train.sum()),held_out_rows=int(test.sum()),training_trajectories=len({r['trajectory_id'] for i,r in enumerate(records) if train[i]})))
    for i,row in enumerate(records):
        row.update(learned_value=float(predictions[i]),raw_learned_value=float(expit(raw_logits[i])),fold_prior=float(priors[i]),fold=int(folds[i]));row.pop('logit_features')
    # Deployment on tasks outside all training tasks uses one full-data fit;
    # its training predictions are never included in the OOF comparisons.
    scaler=StandardScaler().fit(X,sample_weight=weights)
    linear=LogisticRegression(C=.1,max_iter=1000,solver='lbfgs').fit(scaler.transform(X),y,sample_weight=weights)
    calibration=dict(slope=1.,offset=0.,method='Uncalibrated readout') if args.uncalibrated else fit_calibrator(raw_logits,y,weights)
    save(DEST/'value_all_training_tasks.json',dict(fold=-1,row_center=True,anchor_ids=protocol['anchors'],mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=(linear.coef_[0]*calibration['slope']).tolist(),intercept=float(linear.intercept_[0]*calibration['slope']+calibration['offset']),C=.1,calibration=calibration,
        training_tasks=sorted({r['task'] for r in records}),held_out_tasks=[],trajectory_balanced=True,usage='Only tasks absent from training_tasks; full-data fit is not an out-of-fold validation prediction.'))
    comparisons={}
    for key in ['learned_value','raw_learned_value','AB_value','fold_prior']:
        values=np.array([r[key] for r in records]);comparisons[key]=dict(AUC=float(roc_auc_score(y,values,sample_weight=weights)),Brier=float(brier_score_loss(y,values,sample_weight=weights)),
            log_loss=float(log_loss(y,values,sample_weight=weights)),matched_positions=matched_positions(records,key))
    analysis=dict(at=datetime.now(timezone.utc).isoformat(),complete=True,rows=len(records),trajectories=len(counts),tasks=len({r['task'] for r in records}),models=models,comparisons=comparisons,records=records,
        online_deployed=False,main267_policy_unchanged=True,student_weights_updated=False,
        scope='Fixed C=.1, original task folds and trajectory-balanced weighting. Historical native futures, no hyperparameter search; online benefit still requires new paired task runs.')
    save(DEST/'crossfit_analysis.json',analysis)
    print(json.dumps(dict(rows=len(records),trajectories=len(counts),comparisons={k:dict(AUC=v['AUC'],Brier=v['Brier'],matched_pairs=v['matched_positions']['matched_prefix_pairs'],macro_task_accuracy=v['matched_positions']['macro_task_accuracy']) for k,v in comparisons.items()}),indent=2))

if __name__=='__main__':main()
