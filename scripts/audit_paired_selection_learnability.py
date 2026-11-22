"""Task-group crossfit diagnostic for a supervised pre-tool selection head.

This never deploys a selector or reads original heldout tasks. The fixed loss
uses original task weights1/8, including zero-loss ties and missing denominators.
Each model prior/resource stratum is fitted independently. Crossfit predictions
describe collected paid-tail outcomes, not a fair-budget deployment estimate.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path('/cpfs01/pnx/power_agent')
L2 = .01


def vector(row, embeddings):
    resources = row['selection_time_resources']
    limit = resources['original_token_limit']
    b = resources['common_remaining_tokens']
    costs = [h['paid_returned_tokens'] for h in row['heads']]
    # All quantities were observed at the paid raw-head barrier. No final
    # counters, outcome text, task IDs, seed numbers or source paths are used.
    numeric = [1., b/limit, resources['common_remaining_seconds']/600.,
               costs[0]/limit, costs[1]/limit, (costs[1]-costs[0])/limit,
               resources['head_cap']/limit]
    return np.concatenate([embeddings[1]-embeddings[0], numeric])


def fit(x, target, weights):
    active = target != 0
    if not active.any():
        return np.zeros(x.shape[1]), dict(fitted=False, reason='No nonzero training contrast; fallback primary, not an inferred tie in Q')
    sign = np.sign(target)
    amplitude = weights*np.abs(target)
    def objective(theta):
        score = x@theta
        value = np.sum(amplitude*np.logaddexp(0., -sign*score)) + L2/2*float(theta@theta)
        gradient = x.T@(-amplitude*sign*expit(-sign*score)) + L2*theta
        return value, gradient
    solution = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                        options=dict(maxiter=500, gtol=1e-8, ftol=1e-12))
    if not solution.success:
        raise RuntimeError('Actual convex optimizer failed: '+str(solution.message))
    return solution.x, dict(fitted=True, objective=float(solution.fun),
        gradient_max_abs=float(np.max(np.abs(solution.jac))), iterations=int(solution.nit),
        nonzero_training_tasks=int(active.sum()), regularization=L2)


def audit(directory, label_path=ROOT/'artifacts/paired_selection_training_20261012/labels.jsonl'):
    rows = [json.loads(line) for line in (directory/'input_features.jsonl').read_text().splitlines()]
    values = np.load(directory/'head_embeddings.npy')
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest['phase'] != 'complete_no_selector_fit' or values.shape[:2] != (len(rows),2):
        raise ValueError('Embedding snapshot not actually complete/aligned')
    labels = {r['feature_id']:r for r in map(json.loads,Path(label_path).read_text().splitlines())}
    for row in rows:
        label = labels[row['feature_id']]
        for key in ('model', 'resource_stratum', 'public_instruction_group', 'split', 'planned_task_weight'):
            if row[key] != label[key]:
                raise ValueError('Frozen feature/label join mismatch: '+key)
    if any(r['split']!='training' for r in rows):
        raise ValueError('Only original training sources allowed')
    summaries=[];predictions=[];optimizers=[]
    for stratum in ['L131072','L8192']:
        for model in ['Qwen/Qwen3.6-35B-A3B','Qwen/Qwen3.5-35B-A3B']:
            indices=[i for i,r in enumerate(rows)if r['resource_stratum']==stratum and r['model']==model]
            groups=[rows[i]['public_instruction_group']for i in indices]
            if len(groups)!=len(set(groups)):
                raise ValueError('Repeated task group in one prior/stratum')
            if not indices:continue
            x=np.stack([vector(rows[i],values[i])for i in indices])
            target=np.array([labels[rows[i]['feature_id']]['paired_outcome_T']for i in indices])
            weight=np.array([rows[i]['planned_task_weight']for i in indices])
            if not np.all(weight == 1/8):raise ValueError('Original task weights changed')
            theta,full_fit=fit(x,target,weight)
            optimizers.append(dict(stratum=stratum,model=model,full_development_fit=full_fit,
                dimension=x.shape[1],coefficients_exported_for_deployment=False))
            outputs=[]
            if len(indices)>=2:
                for j,index in enumerate(indices):
                    mask=np.arange(len(indices))!=j
                    folded,details=fit(x[mask],target[mask],weight[mask])
                    score=float(x[j]@folded)
                    secondary=bool(score>0)
                    label=labels[rows[index]['feature_id']]
                    a=label['primary_official_reward'];b=label['secondary_official_reward']
                    output=dict(feature_id=rows[index]['feature_id'],stratum=stratum,model=model,
                        omitted_task_group=groups[j],training_groups=[groups[k]for k in range(len(groups))if k!=j],
                        score=score,selected_secondary=secondary,observed_pair_T=float(target[j]),
                        selected_collected_reward=b if secondary else a,
                        primary_collected_reward=a,secondary_collected_reward=b,
                        weighted_selected_minus_primary=(b-a if secondary else 0.)/8,
                        fold_optimizer=details)
                    outputs.append(output);predictions.append(output)
            selected=sum(p['selected_collected_reward']for p in outputs)
            primary=sum(p['primary_collected_reward']for p in outputs)
            secondary=sum(p['secondary_collected_reward']for p in outputs)
            summaries.append(dict(stratum=stratum,model=model,planned_task_groups=8,
                valid_completed_task_groups=len(indices),nonzero_independent_task_groups=int(np.count_nonzero(target)),
                crossfit_available=len(indices)>=2,crossfit_observed_reward_sums=dict(selector=selected,primary=primary,secondary=secondary),
                crossfit_observed_selected_minus_primary_sum=selected-primary,
                missing_groups_not_imputed=8-len(indices),
                original_task_weights_kept=True,
                this_is_collected_tail_diagnostic_not_deployment_accuracy=True))
    return dict(at=datetime.now(timezone.utc).isoformat(),representation_snapshot=str(directory),label_snapshot=str(label_path),
        configuration=dict(objective='sum original weight1/8 *abs(T)*softplus(-sign(T)*f) +L2/2*||theta||^2',
            L2=L2,score='linear frozen embedding difference +7pre-tool numeric features',
            optimizer='L-BFGS-B',threshold='strict score>0; otherwise primary',
            folds='Leave one original task group out, within each separate model/resource stratum',
            hyperparameter_or_threshold_search=False),
        summaries=summaries,predictions=predictions,optimizers=optimizers,
        diagnostic_heads_fitted=any(o['full_development_fit']['fitted']for o in optimizers),
        deployment_selector_exported=False,heldout_labels_read=False,heldout_tasks_opened=False,
        actor_calls=0,API_model_calls=0,actor_policy_parameters_trained=False,
        limitations=['Only a small curated fixed training cohort; these are empirical development-fold results, not an iid generalization certificate.',
            'Correlated branches/models/strata are not independent task replicates.',
            'A directed pair logit is not automatically a global MH energy or a conditional continuation Q value.',
            'Paid-common-tail predictions omit full-resource baseline opportunity cost and collection-to-deployment transport.'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--embedding-directory',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--labels',type=Path,default=ROOT/'artifacts/paired_selection_training_20261012/labels.jsonl')
    args=parser.parse_args()
    report=audit(args.embedding_directory,args.labels)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(output=str(args.output),summaries=report['summaries'])))
