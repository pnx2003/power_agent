"""Exactly one fixed task-nuisance source-NCE fit, no actor or reward labels."""
import json
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path('/cpfs01/pnx/power_agent')
OUT = ROOT / 'artifacts/tmax_success_density_ratio_round27_20261012'


def auc(scores, positive, reference):
    order = np.argsort(scores, kind='stable')
    seen, value, offset = 0., 0., 0
    while offset < len(order):
        end=offset+1
        while end<len(order) and scores[order[end]]==scores[order[offset]]:
            end+=1
        group=order[offset:end]
        wp, wr = positive[group].sum(), reference[group].sum()
        value += wp * (seen + .5*wr)
        seen += wr
        offset=end
    return float(value / (positive.sum()*reference.sum()))


def main():
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
        os.environ.pop(key,None)
    protocol=json.loads((OUT/'protocol.json').read_text())
    encoding=json.loads((OUT/'embedding_manifest.json').read_text())
    assert encoding['phase']=='complete_no_source_fit'
    path=OUT/'fit_manifest.json'
    assert not path.exists(), 'Exactly one fit; preserve prior attempts/results'
    rows=[json.loads(x)for x in (OUT/'public_first_head_features.jsonl').read_text().splitlines()]
    vectors=np.load(OUT/'all_head_embeddings.npy').astype(np.float64)
    assert vectors.shape==(6629,2560) and np.isfinite(vectors).all()
    assert np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-5)
    report=dict(started_at=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
        phase='fixed_source_NCE_fitting', actor_calls=0, model_API_calls=0,
        reward_labels_read=False, source_labels_read=True, heldout_actor_outcomes_read=False,
        representation_weights_changed=False, service_changed=False,
        objective='Sum frozen source-example weights BCE +.01/2||theta||²; task nuisance a=gamma-mean(gamma); beta unpenalized.',
        optimizer_configuration=dict(method='L-BFGS-B',maxiter=2000,ftol=1e-12,gtol=1e-8),
        diagnostic_learning_curve_only=[], protocol=str(OUT/'protocol.json'))
    def save():
        report['updated_at']=datetime.now(timezone.utc).isoformat()
        path.write_text(json.dumps(report,indent=2)+'\n')
    save()
    source=[json.loads(x)for x in (OUT/'source_labels_not_rewards.jsonl').read_text().splitlines()]
    indices={r['feature_id']:i for i,r in enumerate(rows)}
    w0,w1=np.zeros(len(rows)),np.zeros(len(rows))
    for r in source:
        i=indices[r['feature_id']]
        assert rows[i]['split']==r['split']
        (w1 if r['source_class']==1 else w0)[i]+=r['weight']
    train=np.array([i for i,r in enumerate(rows)if r['split']=='source_training'])
    valid=np.array([i for i,r in enumerate(rows)if r['split']=='source_validation'])
    groups=list(dict.fromkeys(rows[i]['task']for i in train))
    assert len(groups)==909 and len(set(rows[i]['task']for i in valid))==227
    assert not set(groups).intersection(rows[i]['task']for i in valid)
    gi={g:i for i,g in enumerate(groups)}
    t=np.array([gi[rows[i]['task']]for i in train])
    x=vectors[train]; z0,z1=w0[train],w1[train]; total=z0+z1
    d=x.shape[1]; ng=len(groups); l2=.01
    def objective(parameters):
        theta,beta=parameters[:d],parameters[d]
        nuisance=parameters[d+1:]; alpha=nuisance-nuisance.mean()
        logits=x@theta+beta+alpha[t]
        loss=float(np.sum(total*np.logaddexp(0.,logits)-z1*logits)+l2/2*(theta@theta))
        residual=total*expit(logits)-z1
        group_gradient=np.bincount(t,weights=residual,minlength=ng)
        gradient=np.concatenate([x.T@residual+l2*theta,[residual.sum()],group_gradient-group_gradient.mean()])
        return loss,gradient
    # One analytic directional check, not a model fit or hyperparameter trial.
    probe=np.linspace(-.003,.003,d+1+ng)
    direction=np.cos(np.arange(len(probe))*.17);direction/=np.linalg.norm(direction)
    epsilon=1e-6
    derivative=(objective(probe+epsilon*direction)[0]-objective(probe-epsilon*direction)[0])/(2*epsilon)
    analytic=objective(probe)[1]@direction
    report['analytic_gradient_directional_error']=float(abs(derivative-analytic))
    assert abs(derivative-analytic)<1e-6
    iteration=0; started=time.perf_counter()
    def callback(parameters):
        nonlocal iteration
        iteration+=1
        loss,gradient=objective(parameters)
        report['diagnostic_learning_curve_only'].append(dict(iteration=iteration,objective=loss,
            gradient_max_abs=float(np.max(abs(gradient))),elapsed_seconds=time.perf_counter()-started))
        if iteration==1 or iteration%20==0:
            report.update(iterations_completed=iteration,optimizer_seconds=time.perf_counter()-started)
            save()
    result=minimize(objective,np.zeros(d+1+ng),jac=True,method='L-BFGS-B',callback=callback,
                    options=dict(maxiter=2000,ftol=1e-12,gtol=1e-8))
    theta,beta=result.x[:d],float(result.x[d])
    alpha=result.x[d+1:]-result.x[d+1:].mean()
    report.update(optimizer_seconds=time.perf_counter()-started,optimizer_success=bool(result.success),
        optimizer_message=str(result.message),iterations=int(result.nit),objective=float(result.fun),
        gradient_max_abs=float(np.max(abs(result.jac))),theta_L2_norm=float(np.linalg.norm(theta)),
        beta=beta,training_task_intercept_sum=float(alpha.sum()))
    # Frozen source potential excludes per-training-task nuisance intercepts.
    np.savez(OUT/'frozen_source_potential.npz',theta=theta,beta=np.asarray(beta))
    (OUT/'training_task_intercepts_audit_only.json').write_text(json.dumps(dict(zip(groups,alpha.tolist())),indent=2)+'\n')
    potentials=vectors@theta+beta
    bytask=defaultdict(list)
    for i,r in enumerate(rows):
        bytask[r['task']].append(i)
    task_stats={r['task']:r for r in protocol['task_statistics']}
    metrics=[]
    for task, ix in bytask.items():
        ix=np.array(ix)
        st=task_stats[task]
        metrics.append(dict(task=task,source_group=rows[ix[0]]['source_group'],split=rows[ix[0]]['split'],
            source_AUC=auc(potentials[ix],w1[ix],w0[ix]),
            positive_trials=st['positive_trials'],all_trials=st['all_trials'],
            member_and_nonmember=0<st['positive_trials']<st['all_trials'],
            empirical_source_head_distinguishable=st['empirical_source_initial_head_TV']>1e-12,
            potential_min=float(potentials[ix].min()),potential_max=float(potentials[ix].max())))
    summaries=[]
    for split in ['source_training','source_validation']:
        observed=[r for r in metrics if r['split']==split]
        mixed=[r for r in observed if r['member_and_nonmember']]
        distinguishable=[r for r in observed if r['empirical_source_head_distinguishable']]
        summaries.append(dict(split=split,tasks=len(observed),
            all_task_macro_source_AUC=float(np.mean([r['source_AUC']for r in observed])),
            member_and_nonmember_tasks=len(mixed),
            member_and_nonmember_macro_source_AUC=float(np.mean([r['source_AUC']for r in mixed])),
            distinguishable_tasks=len(distinguishable),
            distinguishable_macro_source_AUC=float(np.mean([r['source_AUC']for r in distinguishable])),
            all_positive_tasks=len(observed)-len(mixed),
            all_positive_AUC_is_half=bool(all(np.isclose(r['source_AUC'],.5)for r in observed if not r['member_and_nonmember']))))
    predictions=[dict(feature_id=r['feature_id'],task=r['task'],split=r['split'],
                      public_source_potential=float(potentials[i]))for i,r in enumerate(rows)]
    (OUT/'fixed_source_potential_predictions.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in predictions))
    report.update(phase='completed_one_fixed_source_NCE_fit',finished_at=datetime.now(timezone.utc).isoformat(),
        summaries=summaries,task_metrics=metrics,parameter_file=str(OUT/'frozen_source_potential.npz'),
        per_training_task_intercepts_online=False,parameters_deployed=False,
        limits=['Source AUC only, not official success probability or current-agent value.',
               'Validation task intercepts not estimated using source labels; within-task AUC cancels their constant.',
               'Overlap is intentional; all-positive controls remain AUC.5 and no true-failure relabeling occurs.',
               'One fixed source validation is distinct from future current-prior fair-cost independent8 agent evaluation.'])
    save()
    print(json.dumps(dict(manifest=str(path),summaries=summaries,optimizer_seconds=report['optimizer_seconds'],optimizer_success=bool(result.success))),flush=True)


if __name__=='__main__':
    main()
