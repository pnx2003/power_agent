"""Development-only scalar success regression on a frozen pre-tool snapshot.

Individual branch outcomes are correlated observations of one task, with total
task weight 1/8. This script does not supply midpoint features or deploy Q.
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


def vector(row, pair, role):
    r = row['selection_time_resources']
    limit = r['original_token_limit']
    costs = [head['paid_returned_tokens'] for head in row['heads']]
    # Role is not an input. The own raw response embedding and actual resource
    # scalars are available before this branch's first tool execution.
    numeric = [1., r['common_remaining_tokens']/limit,
               r['common_remaining_seconds']/600., costs[role]/limit,
               sum(costs)/limit, r['head_cap']/limit,
               r['prefix_used_tokens']/limit]
    return np.concatenate([pair[role], numeric])


def fit(x, reward, weights):
    def objective(theta):
        score = x @ theta
        value = np.sum(weights*(np.logaddexp(0., score)-reward*score))
        value += L2/2*float(theta @ theta)
        grad = x.T @ (weights*(expit(score)-reward)) + L2*theta
        return value, grad
    result = minimize(objective, np.zeros(x.shape[1]), jac=True,
                      method='L-BFGS-B',
                      options=dict(maxiter=500, gtol=1e-8, ftol=1e-12))
    if not result.success:
        raise RuntimeError(str(result.message))
    return result.x, dict(objective=float(result.fun), iterations=int(result.nit),
                         gradient_max_abs=float(np.max(np.abs(result.jac))))


def audit(directory, label_path):
    rows = [json.loads(s) for s in (directory/'input_features.jsonl').read_text().splitlines()]
    embeddings = np.load(directory/'head_embeddings.npy')
    manifest = json.loads((directory/'manifest.json').read_text())
    if embeddings.shape[:2] != (len(rows), 2) or manifest['phase'] != 'complete_no_selector_fit':
        raise ValueError('Frozen embedding snapshot incomplete')
    lookup = {r['feature_id']: r for r in map(json.loads, label_path.read_text().splitlines())}
    labels = []
    for row in rows:
        label = lookup[row['feature_id']]
        for key in ['model', 'resource_stratum', 'public_instruction_group', 'split', 'planned_task_weight']:
            if label[key] != row[key]:
                raise ValueError('Label/snapshot join mismatch: '+key)
        if row['split'] != 'training' or row['planned_task_weight'] != 1/8:
            raise ValueError('Only original fixed-weight training groups')
        labels.append({k: label[k] for k in ['feature_id', 'model', 'resource_stratum',
            'public_instruction_group', 'split', 'planned_task_weight',
            'primary_official_reward', 'secondary_official_reward']})
    predictions = []; summaries = []
    for stratum in ['L131072', 'L8192']:
        for model in ['Qwen/Qwen3.6-35B-A3B', 'Qwen/Qwen3.5-35B-A3B']:
            indices = [i for i, r in enumerate(rows) if r['model']==model and r['resource_stratum']==stratum]
            if not indices:
                continue
            groups = [rows[i]['public_instruction_group'] for i in indices]
            if len(groups) != len(set(groups)):
                raise ValueError('Duplicate task group')
            x = np.stack([vector(rows[i], embeddings[i], role) for i in indices for role in [0,1]])
            y = np.array([labels[i][key] for i in indices for key in ['primary_official_reward','secondary_official_reward']])
            if not np.all((y==0)|(y==1)):
                raise ValueError('This diagnostic assumes binary official rewards')
            weights = np.full(len(y), 1/16)
            task_indices = np.repeat(np.arange(len(indices)), 2)
            folds = []
            if len(indices)>=2:
                for j, index in enumerate(indices):
                    mask = task_indices != j
                    theta, convergence = fit(x[mask], y[mask], weights[mask])
                    q = expit(x[~mask] @ theta)
                    constant = float(np.mean(y[mask]))
                    actual = y[~mask]
                    selected = int(q[1]>q[0])
                    result = dict(feature_id=rows[index]['feature_id'], model=model,
                        stratum=stratum, omitted_task_group=groups[j],
                        training_groups=[g for k,g in enumerate(groups) if k!=j],
                        scalar_probabilities=q.tolist(), actual_rewards=actual.tolist(),
                        train_only_constant_probability=constant,
                        branch_mean_brier=float(np.mean((q-actual)**2)),
                        constant_branch_mean_brier=float(np.mean((constant-actual)**2)),
                        selected_secondary=bool(selected), selected_reward=float(actual[selected]),
                        primary_reward=float(actual[0]), secondary_reward=float(actual[1]),
                        optimizer=convergence)
                    folds.append(result); predictions.append(result)
            summaries.append(dict(model=model, stratum=stratum, planned_task_groups=8,
                snapshot_valid_task_groups=len(indices), crossfit_available=len(indices)>=2,
                task_equal_mean_brier=float(np.mean([f['branch_mean_brier'] for f in folds])) if folds else None,
                train_constant_mean_brier=float(np.mean([f['constant_branch_mean_brier'] for f in folds])) if folds else None,
                observed_reward_sums={k:sum(f[k+'_reward'] for f in folds) for k in ['selected','primary','secondary']},
                empirical_fixed_weight_selected_minus_primary=sum((f['selected_reward']-f['primary_reward'])/8 for f in folds),
                missing_groups_not_imputed=8-len(indices)))
    return dict(at=datetime.now(timezone.utc).isoformat(), representation_snapshot=str(directory),
        frozen_labels=labels, input_boundary='Initial raw-head paid-common-b barrier only; no midpoint reconstruction',
        configuration=dict(objective='sum branch weight1/16 *binary BCE + .01/2 ||theta||^2',
            regularization=L2, group_weight=1/8, branches_per_group=2,
            feature='own frozen head embedding +7 legitimate pre-tool resource scalars',
            optimizer='L-BFGS-B', folds='whole task LOO within prior/resource stratum',
            selection='larger predicted scalar; exact tie primary',
            configuration_chosen_after_development_labels_known=True,
            hyperparameter_search=False),
        summaries=summaries, predictions=predictions, actor_calls=0, model_API_calls=0,
        actor_policy_trained=False, deployed=False, heldout_source_or_labels_read=False,
        limitations=['Two branch labels do not give two independent tasks.',
            'Scalar success targets describe collected continuation at recorded resources; no uniform error or covariance certificate.',
            'Leave-task-out performance on this small curated cohort is developmental, not deployment accuracy.',
            'Midpoint common-b promotion and full-budget baseline require separate actual protocols and evidence.'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--embedding-directory',type=Path,required=True)
    parser.add_argument('--labels',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=audit(args.embedding_directory,args.labels)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(output=str(args.output),summaries=report['summaries'])))
