"""One fixed semantic own-state potential diagnostic, no actor/service changes."""
import json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from scipy.special import expit
from scripts.audit_public_progress_scalar_Q import ROOT,fit,objective

OUT=ROOT/'artifacts/public_K1_semantic_Q_round26_20261012'
def lines(path):return [json.loads(line)for line in Path(path).read_text().splitlines()]

def main():
    path=OUT/'fit_report.json'
    if path.exists():raise RuntimeError('One frozen semantic analysis already executed; no repeatfit')
    protocol=json.loads((OUT/'protocol.json').read_text());manifest=json.loads((OUT/'embedding_manifest.json').read_text())
    if manifest['phase']!='complete_no_scalar_fit':raise RuntimeError('Actual frozen K1 embeddings not complete')
    rows=lines(OUT/'input_features.jsonl');embeddings=np.load(OUT/'K1_embeddings.npy')
    assert len(rows)==60 and embeddings.shape==(60,2560)
    assert manifest['labels_read']is False and manifest['norm_finite_passed']is True
    assert np.isfinite(embeddings).all()and np.allclose(np.linalg.norm(embeddings,axis=1),1,atol=1e-5)
    # Public own-state embeddings and actual common returned-token balance only.
    x=np.concatenate([embeddings,np.ones((60,1)),np.asarray([
        row['common_remaining_tokens']/row['original_total_limit']for row in rows])[:,None]],axis=1)
    assert np.isfinite(x).all()
    vectors_finished_at=datetime.now(timezone.utc).isoformat()
    labels={r['feature_id']:r['official_reward']for r in lines(protocol['label_source'])}
    y=np.asarray([labels[row['feature_id']]for row in rows],float)
    assert np.all((y==0)|(y==1))
    paid={r['feature_id']:r for r in lines(ROOT/'artifacts/paired_selection_training_20261012/labels.jsonl')}
    taskmap={row['group']:row['task']for row in rows};assert set(taskmap)==set(range(8))
    summaries=[];predictions=[];missing=[];gradient_check=None
    for model in('Qwen/Qwen3.6-35B-A3B','Qwen/Qwen3.5-35B-A3B'):
        for stratum in('L131072','L8192'):
            indices=[i for i,r in enumerate(rows)if r['model']==model and r['resource_stratum']==stratum]
            tasks=sorted({rows[i]['task']for i in indices});folds=[]
            for group,task in sorted(taskmap.items()):
                roles={rows[i]['branch_role']for i in indices if rows[i]['task']==task}
                missing.append(dict(model=model,stratum=stratum,group=group,task=task,
                    actual_roles=sorted(roles),missing_roles=sorted({0,1}-roles),fixed_task_weight=1/8))
            for task in tasks:
                train=[i for i in indices if rows[i]['task']!=task]
                test=sorted([i for i in indices if rows[i]['task']==task],key=lambda i:rows[i]['branch_role'])
                training_tasks=sorted({rows[i]['task']for i in train})
                if len(training_tasks)<protocol['fit']['minimum_independent_training_task_groups']:continue
                weights=np.full(len(train),1/16)
                if gradient_check is None:
                    theta=np.linspace(-.01,.01,x.shape[1]);direction=np.cos(np.arange(x.shape[1],dtype=float));direction/=np.linalg.norm(direction)
                    grad=objective(theta,x[train],y[train],weights,.01)[1];eps=1e-6
                    numeric=(objective(theta+eps*direction,x[train],y[train],weights,.01)[0]-
                        objective(theta-eps*direction,x[train],y[train],weights,.01)[0])/(2*eps)
                    error=abs(float(grad@direction)-numeric);assert error<1e-7
                    gradient_check=dict(fixed_direction_central_difference_abs_error=error,no_extra_fit=True)
                theta,optimizer=fit(x[train],y[train],weights,protocol['fit']);constant=float(np.mean(y[train]))
                phi=x[test]@theta;q=expit(phi);branches=[]
                for i,logit,probability in zip(test,phi,q):
                    row=rows[i];probability=float(probability);reward=float(y[i])
                    branches.append(dict(feature_id=row['feature_id'],role=row['branch_role'],own_logit_potential=float(logit),
                        predicted_success=probability,actual_official_reward=reward,
                        Brier=(probability-reward)**2,train_constant_Brier=(constant-reward)**2,
                        common_K1_remaining_tokens=row['common_remaining_tokens'],exact_remaining_seconds=None))
                record=dict(model=model,stratum=stratum,task=task,whole_task_held_out=True,
                    training_tasks=training_tasks,training_task_count=len(training_tasks),branches=branches,
                    train_constant_probability=constant,optimizer=optimizer,selected_role=None)
                if {b['role']for b in branches}=={0,1}:
                    assert branches[0]['common_K1_remaining_tokens']==branches[1]['common_K1_remaining_tokens']
                    choice=int(q[1]>q[0]);record.update(selected_role=choice,
                        selected_reward=float(y[test[choice]]),paid_primary_reference_reward=float(y[test[0]]),
                        secondary_reward=float(y[test[1]]),potential_difference=float(phi[1]-phi[0]),
                        actual_auxiliary_pair_output_tokens=paid[rows[test[0]]['parent_pair_feature_id']]['aggregate_paid_returned_tokens'])
                predictions.append(record);folds.append(record)
            b=[branch for f in folds for branch in f['branches']];pairs=[f for f in folds if f['selected_role']is not None]
            contrast=[f for f in pairs if f['paid_primary_reference_reward']!=f['secondary_reward']]
            summaries.append(dict(model=model,stratum=stratum,original_planned_tasks=8,original_planned_branches=16,
                actual_K1_tasks=len(tasks),actual_K1_rows=len(indices),LOO_tasks=len(folds),
                minimum_training_task_count=min((f['training_task_count']for f in folds),default=None),
                conditional_observed_Brier=float(np.mean([v['Brier']for v in b]))if b else None,
                conditional_train_constant_Brier=float(np.mean([v['train_constant_Brier']for v in b]))if b else None,
                fixed_planned_weight_Brier_known_contribution=sum(v['Brier']/16 for v in b),
                within_pair_comparisons=len(pairs),selected_passes=sum(f['selected_reward']for f in pairs),
                paid_primary_reference_passes=sum(f['paid_primary_reference_reward']for f in pairs),
                secondary_passes=sum(f['secondary_reward']for f in pairs),
                selected_pass_rate_observed=sum(f['selected_reward']for f in pairs)/len(pairs)if pairs else None,
                selected_minus_paid_primary_known_weight_contribution=sum((f['selected_reward']-f['paid_primary_reference_reward'])/8 for f in pairs),
                mixed_outcome_tasks=len(contrast),mixed_outcome_correct_selections=sum(f['selected_reward']==max(f['paid_primary_reference_reward'],f['secondary_reward'])for f in contrast),
                contrast_diagnosis=[{k:f[k]for k in('task','selected_role','selected_reward','paid_primary_reference_reward','secondary_reward','potential_difference')}for f in contrast],
                missing_task_comparisons=8-len(pairs),actual_auxiliary_pair_output_tokens=sum(f['actual_auxiliary_pair_output_tokens']for f in pairs)))
    numeric=json.loads((ROOT/'artifacts/public_first_head_feedback_Q_round26_20261012/report.json').read_text())
    result=dict(at=datetime.now(timezone.utc).isoformat(),protocol=str(OUT/'protocol.json'),
        embeddings=str(OUT/'K1_embeddings.npy'),actual_inputs=str(OUT/'actual_embedding_inputs.jsonl'),
        public_vectors_validated_before_label_join=vectors_finished_at,feature_dimensions=x.shape[1],
        actual_embedding_load_seconds=manifest['load_seconds'],actual_embedding_seconds=manifest['embedding_seconds'],
        cuda_peak_allocated_bytes=manifest['cuda_peak_allocated_bytes'],actual_truncated_rows=manifest['rows_with_any_segment_truncation'],
        truncation_manifest=str(OUT/'embedding_manifest.json'),summaries=summaries,predictions=predictions,
        missing_original_planned_groups=missing,gradient_check=gradient_check,
        previous_numeric_same_K1_rows_summary=numeric['summaries'],
        deployed=False,actor_calls=0,model_API_calls=0,heldout_read=False,service_weights_changed=False,
        fitted_parameters_exported=False,hyperparameter_search=False,models_or_strata_pooled=False,
        local_encoding_monetary_cost_unknown=True,
        limitation='New semantic hypothesis after development labels already seen, whole-task LOO is exploratory. Labels target original immediate branch-specific K1 timing and after-both grading; unknown exacttime remains null. An actual future wait-for-both K1 selector may change deadlines/process/background/queue states and solo grading. No independent heldout gain, causal semantic improvement, actor-RL or fair-budget/deployment certificate. Auxiliary collection costs retained; hypothetical online encoding/scoring compute/time not zero-priced.')
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(output=str(path),summaries=summaries)))

if __name__=='__main__':main()
