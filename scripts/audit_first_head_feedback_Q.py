"""One frozen numerical K1 exploratory Q fit, whole-task LOO, no new actors."""
import json
from datetime import datetime,timezone
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.special import expit
from scripts.read_first_paid_head_feedback import read_first_paid_head_feedback
from scripts.audit_public_progress_scalar_Q import fit,objective,ROOT

OUT=ROOT/'artifacts/public_first_head_feedback_Q_round26_20261012'

def lines(path):return [json.loads(line)for line in Path(path).read_text().splitlines()]

def vector(row,protocol):
    p=row['progress'];r=row['resources'];latest=p['last_observed_output_cue_counts']
    return np.asarray([1.,r['common_remaining_tokens']/r['original_total_limit'],
        p['executed_command_records']/128.,p['observation_payload_lines']/1000.,
        float(latest['missing_file']>0),float(latest['command_not_found']>0),
        float(latest['git_checkout_blocked']>0),
        float(any(latest[name]>0 for name in protocol['other_error_cues'])),
        float(p['pending_completion_after_first_head'])],float)

def main():
    output=OUT/'report.json'
    if output.exists():raise RuntimeError('Frozen K1 diagnostic already executed; no automatic repeat fit')
    protocol=json.loads((OUT/'protocol.json').read_text())
    pairs=lines(protocol['source_pair_features']);rows=[];coverage=[]
    assert len(pairs)==30
    for pair in pairs:
        for role in(0,1):
            try:
                row=read_first_paid_head_feedback(pair,role);assert np.isfinite(vector(row,protocol)).all()
                rows.append(row);coverage.append(dict(pair=pair['feature_id'],role=role,status='actual_K1_exported'))
            except (ValueError,AssertionError,KeyError,FileNotFoundError)as error:
                coverage.append(dict(pair=pair['feature_id'],role=role,status='missing_actual_K1',error=type(error).__name__+': '+str(error)))
    (OUT/'features.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n'for row in rows))
    features_finished_at=datetime.now(timezone.utc).isoformat()
    # Only after literal K1 features have been constructed and persisted join
    # already-known valid historical official outcomes, strictly separate.
    pair_labels={label['feature_id']:label for label in lines(protocol['source_pair_labels'])}
    rewards={row['feature_id']:pair_labels[row['parent_pair_feature_id']]
        ['primary_official_reward'if row['branch_role']==0 else'secondary_official_reward']for row in rows}
    (OUT/'labels.jsonl').write_text(''.join(json.dumps(dict(feature_id=row['feature_id'],official_reward=rewards[row['feature_id']],
        scope='Offline diagnostic label, not an input'))+'\n'for row in rows))
    taskmap={pair['public_instruction_group']:pair['task']for pair in pairs}
    assert set(taskmap)==set(range(8))
    predictions=[];summaries=[];missing=[];gradient_check=None
    for model in('Qwen/Qwen3.6-35B-A3B','Qwen/Qwen3.5-35B-A3B'):
        for stratum in('L131072','L8192'):
            selected=[row for row in rows if row['model']==model and row['resource_stratum']==stratum]
            tasks=sorted({row['task']for row in selected});folds=[]
            for group,task in sorted(taskmap.items()):
                test=[row for row in selected if row['task']==task]
                roles={r['branch_role']for r in test}
                missing.append(dict(model=model,stratum=stratum,task=task,group=group,
                    actual_K1_roles=sorted(roles),missing_roles=sorted({0,1}-roles),planned_task_weight=1/8))
            for task in tasks:
                train=[row for row in selected if row['task']!=task]
                test=sorted([row for row in selected if row['task']==task],key=lambda row:row['branch_role'])
                training_tasks=sorted({row['task']for row in train})
                if len(training_tasks)<2:continue
                x=np.stack([vector(row,protocol)for row in train]);y=np.asarray([rewards[row['feature_id']]for row in train],float)
                assert np.all((y==0)|(y==1));weights=np.full(len(train),1/16)
                if gradient_check is None:
                    theta=np.linspace(-.1,.1,x.shape[1]);analytic=objective(theta,x,y,weights,.01)[1];eps=1e-6
                    numeric=np.asarray([(objective(theta+np.eye(x.shape[1])[j]*eps,x,y,weights,.01)[0]-
                        objective(theta-np.eye(x.shape[1])[j]*eps,x,y,weights,.01)[0])/(2*eps)for j in range(x.shape[1])])
                    maximum=float(np.max(np.abs(analytic-numeric)));assert maximum<1e-7
                    gradient_check=dict(central_difference_max_abs=maximum,additional_fit=False)
                theta,optimizer=fit(x,y,weights,protocol['fit']);constant=float(np.mean(y));branches=[]
                for row in test:
                    q=float(expit(vector(row,protocol)@theta));actual=float(rewards[row['feature_id']])
                    branches.append(dict(feature_id=row['feature_id'],role=row['branch_role'],probability=q,
                        actual_official_reward=actual,brier=(q-actual)**2,constant_brier=(constant-actual)**2,
                        common_K1_remaining_tokens=row['resources']['common_remaining_tokens'],
                        exact_remaining_seconds=None,first_feedback_UTC=row['resources']['actual_first_post_tool_UTC_timestamp']))
                entry=dict(model=model,stratum=stratum,task=task,training_tasks=training_tasks,
                    training_task_count=len(training_tasks),branches=branches,optimizer=optimizer,
                    train_only_constant=constant,whole_task_held_out=True,selected_role=None)
                if {r['role']for r in branches}=={0,1}:
                    a,b=branches;choice=int(b['probability']>a['probability']);assert a['common_K1_remaining_tokens']==b['common_K1_remaining_tokens']
                    entry.update(selected_role=choice,selected_reward=branches[choice]['actual_official_reward'],
                        paid_primary_reference_reward=a['actual_official_reward'],secondary_reward=b['actual_official_reward'],
                        actual_pair_auxiliary_output_tokens=pair_labels[test[0]['parent_pair_feature_id']]['aggregate_paid_returned_tokens'])
                predictions.append(entry);folds.append(entry)
            branch=[b for f in folds for b in f['branches']];complete=[f for f in folds if f['selected_role']is not None]
            contrast=[f for f in complete if f['paid_primary_reference_reward']!=f['secondary_reward']]
            summaries.append(dict(model=model,stratum=stratum,planned_tasks=8,planned_branches=16,
                actual_K1_tasks=len(tasks),actual_K1_rows=len(selected),predicted_tasks=len(folds),
                minimum_training_task_count=min((f['training_task_count']for f in folds),default=None),
                conditional_observed_Brier=float(np.mean([b['brier']for b in branch]))if branch else None,
                conditional_train_constant_Brier=float(np.mean([b['constant_brier']for b in branch]))if branch else None,
                fixed_planned_weight_Brier_known_contribution=sum(b['brier']/16 for b in branch),
                complete_pair_comparisons=len(complete),mixed_outcome_tasks=len(contrast),
                observed_selected_reward_sum=sum(f['selected_reward']for f in complete),
                observed_paid_primary_reference_reward_sum=sum(f['paid_primary_reference_reward']for f in complete),
                observed_secondary_reward_sum=sum(f['secondary_reward']for f in complete),
                selected_minus_paid_primary_fixed_weight_known_contribution=sum((f['selected_reward']-f['paid_primary_reference_reward'])/8 for f in complete),
                contrast_task_diagnosis=[{k:f[k]for k in ['task','selected_role','selected_reward','paid_primary_reference_reward','secondary_reward']}for f in contrast],
                missing_pair_comparisons=8-len(complete),actual_pair_auxiliary_output_tokens=sum(f['actual_pair_auxiliary_output_tokens']for f in complete)))
    K4=json.loads((ROOT/'artifacts/public_progress_value_inputs_round26_20261012/report.json').read_text())
    result=dict(at=datetime.now(timezone.utc).isoformat(),protocol=str(OUT/'protocol.json'),
        public_K1_features_finished_before_label_join=features_finished_at,
        source_pairs=30,source_eligible_roles=60,original_planned_roles=64,K1_rows=len(rows),
        K4_comparable_original_rows=K4['initial_boundary4_present'],coverage=coverage,
        empty_head_turns_preserved=sum(row['progress']['executed_command_records']==0 for row in rows),
        first_head_terminal_turns_preserved=sum(row['public_first_turn']['terminal']is True for row in rows),
        actual_K1_exact_time_known_rows=0,unknown_time_not_imputed=True,features=protocol['features'],
        summaries=summaries,predictions=predictions,missing_original_planned_groups=missing,gradient_check=gradient_check,
        token_resource_proof='All60 roles match the first native head sample; original common budget snapshot b0=L-h0-h1, P0. Native tool execution/transition emits sample before next model-generation loop, so tools spend no additional returned tokens. Prefix heads/observations are matched, not final outputs. Tools consume real deadline; K1 time remains unrecorded.',
        counterfactual_limit='Historical branches each continue immediately after their own first tools, potentially before peer tools finish. An actual two-environment K1 selection waits for both and may alter remaining time, background process state, queue latency and later grading. These retrospective labels do not certify that waiting/deployed continuation law; no current actor implements K1 selection.',
        deployed=False,actor_calls=0,VM_calls=0,GPU_calls=0,encoder_calls=0,heldout_read=False,
        hyperparameter_search=False,parameters_exported=False,
        limitation='Exploratory numerical fixedschema LOO; historical labels already known in development. Originalpi_H model/strata separate, both costs charged and common token remainder, but own K1 time unknown. Allplanned missing groups retained, no renormalized fitweights, no current-policy/generalization/fair-budget gain certificate.')
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(report=str(output),K1_rows=len(rows),K4_rows=result['K4_comparable_original_rows'],summaries=summaries)))

if __name__=='__main__':main()
