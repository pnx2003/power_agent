"""One frozen exploratory scalar-Q diagnostic, whole-task LOO; no deployment."""
import json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT=Path('/cpfs01/pnx/power_agent')
OUT=ROOT/'artifacts/public_progress_scalar_Q_diagnostic_round26_20261012'

def lines(path):return [json.loads(s)for s in path.read_text().splitlines()]

def vector(row,protocol):
    p=row['progress'];r=row['resources'];latest=p['last_observed_output_cue_counts']
    values=[1.,r['target_branch_local_remaining_tokens']/r['original_total_limit'],
        r['capture_remaining_seconds']/600.,p['executed_command_records']/128.,
        p['observation_payload_lines']/1000.,float(latest['missing_file']>0),
        float(latest['command_not_found']>0),float(latest['git_checkout_blocked']>0),
        float(any(latest[name]>0 for name in protocol['other_error_cues'])),
        float(p['pending_completion_before']) if isinstance(p['pending_completion_before'],bool) else None]
    return values

def objective(theta,x,y,weights,l2):
    logits=x@theta
    return (float(np.sum(weights*(np.logaddexp(0.,logits)-y*logits))+l2/2*(theta@theta)),
            x.T@(weights*(expit(logits)-y))+l2*theta)

def fit(x,y,weights,configuration):
    r=minimize(objective,np.zeros(x.shape[1]),args=(x,y,weights,configuration['L2']),
        jac=True,method='L-BFGS-B',options={k:configuration[k]for k in ('maxiter','gtol','ftol')})
    if not r.success:raise RuntimeError(str(r.message))
    return r.x,dict(success=bool(r.success),iterations=int(r.nit),objective=float(r.fun),
        gradient_max_abs=float(np.max(np.abs(r.jac))))

def main():
    destination=OUT/'report.json'
    if destination.exists():raise RuntimeError('Frozen diagnostic already executed; no automatic refit')
    protocol=json.loads((OUT/'protocol.json').read_text())
    schema=json.loads(Path(protocol['source_schema']).read_text())
    assert schema['schema']=='public-progress-observables-v1'
    public=[r for r in lines(Path(protocol['source_features']))if r['boundary']==4 and r['resource_stratum']in ('L8192','L131072')]
    # Validate public vectors and exclusion before the separate label join.
    encoded={}
    for r in public:
        assert r['planned_branch_weight']==1/16 and r['planned_task_weight']==1/8
        assert r['progress']['current_proposed_tools_already_executed']is False
        values=vector(r,protocol)
        encoded[r['feature_id']]=None if any(v is None for v in values)else np.asarray(values,dtype=float)
        if encoded[r['feature_id']]is not None:assert np.isfinite(encoded[r['feature_id']]).all()
    validated_at=datetime.now(timezone.utc).isoformat()
    rewards={r['feature_id']:r['official_reward']for r in lines(Path(protocol['source_labels_separate']))}
    paid_lookup={r['feature_id']:r for r in lines(ROOT/'artifacts/paired_selection_training_20261012/labels.jsonl')}
    # The original order is taken from actual feature metadata task/group, not
    # reward ranking. The fixed cohort inventory also retains missing groups.
    existing=lines(ROOT/'artifacts/paired_selection_training_20261012/features.jsonl')
    task_by_group={r['public_instruction_group']:r['task']for r in existing}
    assert set(task_by_group)==set(range(8))
    summaries=[];predictions=[];missing=[];gradient_check=None
    for model in ('Qwen/Qwen3.6-35B-A3B','Qwen/Qwen3.5-35B-A3B'):
        for stratum in ('L131072','L8192'):
            rows=[r for r in public if r['model']==model and r['resource_stratum']==stratum]
            rows=[r for r in rows if encoded[r['feature_id']]is not None]
            tasks=sorted({r['task']for r in rows})
            by_task={task:[r for r in rows if r['task']==task]for task in tasks}
            for group,task in sorted(task_by_group.items()):
                roles={r['branch_role']for r in by_task.get(task,[])}
                missing.append(dict(model=model,stratum=stratum,group=group,task=task,
                    snapshot_roles=sorted(roles),missing_roles=sorted({0,1}-roles),
                    planned_task_weight=1/8,missing_not_imputed=True))
            folds=[]
            for task in tasks:
                train=[r for r in rows if r['task']!=task]
                test=by_task[task]
                groups=sorted({r['task']for r in train})
                if len(groups)<protocol['fit']['minimum_independent_training_task_groups']:
                    folds.append(dict(task=task,status='insufficient_independent_training_tasks',training_task_count=len(groups)))
                    continue
                x=np.stack([encoded[r['feature_id']]for r in train]);y=np.asarray([rewards[r['feature_id']]for r in train],float)
                assert np.all((y==0)|(y==1))
                weights=np.full(len(train),1/16.)
                if gradient_check is None:
                    theta=np.linspace(-.1,.1,x.shape[1]);analytic=objective(theta,x,y,weights,.01)[1];eps=1e-6
                    numeric=np.asarray([(objective(theta+np.eye(x.shape[1])[j]*eps,x,y,weights,.01)[0]-
                        objective(theta-np.eye(x.shape[1])[j]*eps,x,y,weights,.01)[0])/(2*eps)for j in range(x.shape[1])])
                    error=float(np.max(np.abs(analytic-numeric)))
                    assert error<1e-7
                    gradient_check=dict(method='central difference at fixed theta, no additional fitting',maximum_absolute_error=error)
                theta,optimizer=fit(x,y,weights,protocol['fit'])
                constant=float(np.sum(weights*y)/weights.sum())
                branches=[]
                for r in sorted(test,key=lambda r:r['branch_role']):
                    q=float(expit(encoded[r['feature_id']]@theta));reward=float(rewards[r['feature_id']])
                    branches.append(dict(feature_id=r['feature_id'],branch_role=r['branch_role'],probability=q,
                        actual_official_reward=reward,brier=(q-reward)**2,constant_brier=(constant-reward)**2,
                        own_remaining_tokens=r['resources']['target_branch_local_remaining_tokens'],
                        own_remaining_seconds=r['resources']['capture_remaining_seconds']))
                entry=dict(model=model,stratum=stratum,task=task,status='whole_task_held_out',
                    training_tasks=groups,training_task_count=len(groups),training_branches=len(train),
                    task_weight=1/8,branch_weight=1/16,train_only_constant=constant,branches=branches,optimizer=optimizer)
                if {r['branch_role']for r in branches}=={0,1}:
                    a,b=branches;selected=int(b['probability']>a['probability'])
                    entry.update(selected_role=selected,selected_reward=branches[selected]['actual_official_reward'],
                        paid_primary_reference_reward=a['actual_official_reward'],secondary_reward=b['actual_official_reward'],
                        candidate_specific_b_difference=b['own_remaining_tokens']-a['own_remaining_tokens'],
                        actual_pair_auxiliary_paid_output_tokens=paid_lookup[test[0]['parent_pair_feature_id']]['aggregate_paid_returned_tokens'])
                else:entry['selected_role']=None
                folds.append(entry);predictions.append(entry)
            predicted=[f for f in folds if f['status']=='whole_task_held_out']
            branch_predictions=[b for f in predicted for b in f['branches']]
            pairs=[f for f in predicted if f['selected_role']is not None]
            fixed_brier=sum(b['brier']/16 for b in branch_predictions)
            constant_fixed=sum(b['constant_brier']/16 for b in branch_predictions)
            omitted_weight=1-len(branch_predictions)/16
            summaries.append(dict(model=model,stratum=stratum,planned_tasks=8,planned_branches=16,
                actual_K4_tasks=len(tasks),actual_K4_branches=len(rows),predicted_tasks=len(predicted),
                minimum_training_task_count=min((f['training_task_count']for f in predicted),default=None),
                conditional_observed_Brier=float(np.mean([b['brier']for b in branch_predictions]))if branch_predictions else None,
                conditional_train_constant_Brier=float(np.mean([b['constant_brier']for b in branch_predictions]))if branch_predictions else None,
                fixed_planned_weight_Brier_known_contribution=fixed_brier,
                hypothetical_missing_unit_loss_completion_range=[fixed_brier,fixed_brier+omitted_weight],
                missing_loss_range_is_not_actual_full_cohort_Brier=True,
                fixed_train_constant_Brier_known_contribution=constant_fixed,
                complete_pair_argmax_comparisons=len(pairs),
                observed_selected_reward_sum=sum(f['selected_reward']for f in pairs),
                observed_paid_primary_reference_reward_sum=sum(f['paid_primary_reference_reward']for f in pairs),
                observed_secondary_reward_sum=sum(f['secondary_reward']for f in pairs),
                mixed_outcome_task_count=sum(f['paid_primary_reference_reward']!=f['secondary_reward']for f in pairs),
                observed_secondary_selected_count=sum(f['selected_role']==1 for f in pairs),
                selected_minus_paid_primary_fixed_weight_known_contribution=sum((f['selected_reward']-f['paid_primary_reference_reward'])/8 for f in pairs),
                missing_task_pair_comparisons=8-len(pairs),
                actual_pair_auxiliary_paid_output_tokens=sum(f['actual_pair_auxiliary_paid_output_tokens']for f in pairs),
                no_unknown_score_imputed=True))
    result=dict(at=datetime.now(timezone.utc).isoformat(),protocol=str(OUT/'protocol.json'),schema=protocol['source_schema'],
        public_vectors_validated_before_this_label_join_at=validated_at,features=protocol['features'],
        summaries=summaries,predictions=predictions,missing_planned_groups=missing,gradient_check=gradient_check,
        feature_rows34=len(public),pi_M_rows_excluded=True,models_or_strata_pooled=False,
        parameters_exported=False,hyperparameter_search=False,actor_calls=0,VM_calls=0,GPU_calls=0,encoder_calls=0,
        deployed=False,heldout_read=False,
        limitation='Exploratory developmental LOO of observed pi_H K4 states at candidate-specific branch-local tokens/time and after-both auxiliary grading. Not same-common-state counterfactual Q, not pi_M commonb, not solo continuation or paid deployment gain. Conditional observed Brier uses available snapshots explicitly; fixed weights and missing planned groups remain reported. Earlier initial-embedding diagnostics have different representation/boundary/coverage, so numerical comparison is not an incremental-feature ablation.')
    destination.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(output=str(destination),summaries=summaries,gradient_check=gradient_check)))

if __name__=='__main__':main()
