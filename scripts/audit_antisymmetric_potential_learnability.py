"""Development-only scalar-potential differences from frozen paid raw heads.

Chosen after observing development diagnostics. Same fixed L2 and whole-task
LOO as the previous directed model; no actor RL, deployment or heldout access.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scripts.audit_paired_selection_learnability import fit, L2


def own_features(row, embedding, role):
    return np.concatenate([embedding, [row['heads'][role]['paid_returned_tokens']/
        row['selection_time_resources']['original_token_limit']]])


def audit(directory, label_path):
    rows=[json.loads(s)for s in (directory/'input_features.jsonl').read_text().splitlines()]
    embeddings=np.load(directory/'head_embeddings.npy')
    manifest=json.loads((directory/'manifest.json').read_text())
    assert manifest['phase']=='complete_no_selector_fit' and embeddings.shape[:2]==(len(rows),2)
    labels={r['feature_id']:r for r in map(json.loads,label_path.read_text().splitlines())}
    for row in rows:
        assert row['split']=='training' and row['planned_task_weight']==1/8
        for key in ['model','resource_stratum','public_instruction_group','split','planned_task_weight']:
            assert row[key]==labels[row['feature_id']][key]
    predictions=[];summaries=[];geometry=[]
    for stratum in ['L131072','L8192']:
        for model in ['Qwen/Qwen3.6-35B-A3B','Qwen/Qwen3.5-35B-A3B']:
            indices=[i for i,r in enumerate(rows)if r['model']==model and r['resource_stratum']==stratum]
            if not indices:continue
            groups=[rows[i]['public_instruction_group']for i in indices]
            assert len(groups)==len(set(groups))
            own=np.stack([[own_features(rows[i],embeddings[i,r],r)for r in [0,1]]for i in indices])
            x=own[:,1]-own[:,0]
            target=np.array([labels[rows[i]['feature_id']]['paired_outcome_T']for i in indices])
            weights=np.full(len(indices),1/8)
            full,full_fit=fit(x,target,weights)
            folds=[]
            for j,index in enumerate(indices):
                mask=np.arange(len(indices))!=j
                theta,details=fit(x[mask],target[mask],weights[mask])
                score=float(x[j]@theta); swapped=float((own[j,0]-own[j,1])@theta)
                a=labels[rows[index]['feature_id']]['primary_official_reward']
                b=labels[rows[index]['feature_id']]['secondary_official_reward']
                selected=b if score>0 else a
                fold=dict(feature_id=rows[index]['feature_id'],stratum=stratum,model=model,
                    omitted_task_group=groups[j],training_groups=[g for k,g in enumerate(groups)if k!=j],
                    score=score,swapped_score=swapped,swap_residual=abs(score+swapped),
                    selected_secondary=score>0,observed_pair_T=float(target[j]),
                    selected_collected_reward=selected,primary_collected_reward=a,
                    secondary_collected_reward=b,fold_optimizer=details)
                folds.append(fold);predictions.append(fold)
            active=np.flatnonzero(target)
            if len(active)==2:
                i,j=active
                geometry.append(dict(stratum=stratum,model=model,
                    contrast_groups=[groups[i],groups[j]],
                    embedding_difference_dot=float(x[i,:-1]@x[j,:-1]),
                    own_cost_difference_product=float(x[i,-1]*x[j,-1]),
                    full_difference_dot=float(x[i]@x[j]),
                    actual_targets=target[active].tolist()))
            sums={k:sum(f[k+'_collected_reward']for f in folds)for k in ['selected','primary','secondary']}
            summaries.append(dict(stratum=stratum,model=model,planned_task_groups=8,
                valid_completed_task_groups=len(indices),nonzero_independent_task_groups=int(np.count_nonzero(target)),
                crossfit_observed_reward_sums=sums,selected_minus_primary=sums['selected']-sums['primary'],
                missing_groups_not_imputed=8-len(indices),maximum_swap_residual=max(f['swap_residual']for f in folds),
                full_fit=full_fit,coefficients_exported_for_deployment=False))
    return dict(at=datetime.now(timezone.utc).isoformat(),representation_snapshot=str(directory),
        label_snapshot=str(label_path),configuration=dict(
            feature='Own frozen raw-head embedding and own paid-head-cost/L; pair score is potential(Y)-potential(X)',
            common_scalar_features_removed=['constant','common_b','common_time','head_cap','sum_head_costs'],
            objective='1/8 *abs(T)*softplus(-sign(T)*score) + .01/2 ||theta||^2',L2=L2,
            folds='Whole task LOO, separate prior and resource stratum',
            configuration_chosen_after_development_outcomes_known=True,hyperparameter_search=False),
        summaries=summaries,predictions=predictions,contrast_geometry=geometry,
        actor_calls=0,API_model_calls=0,actor_policy_trained=False,heldout_read=False,deployed=False,
        limitations=['Antisymmetry and scalar-potential structure do not imply success calibration or correct ordering.',
            'Only two independent observed contrast tasks, reused across priors.',
            'Collected common-tail folds exclude full-budget opportunity costs and solo-promotion transport.',
            'Changing features after development outcomes is exploratory; no new heldout claim.'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--embedding-directory',type=Path,required=True)
    parser.add_argument('--labels',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report=audit(args.embedding_directory,args.labels)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(output=str(args.output),summaries=report['summaries'],geometry=report['contrast_geometry'])))
