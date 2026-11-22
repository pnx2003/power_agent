"""R31 exactly one fourth-PREACTION CPU pairwise fit; no validation tuning/deployment."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scripts.verified_RL_pairwise_core_round30 import contrast_groups, objective, group_metrics, whole_task_bootstrap


def stamp():return datetime.now(timezone.utc).isoformat()


def coverage(out, rows, groups):
    metadata=json.loads((out/'metadata_rows_all.json').read_text())
    eligible=[r for r in metadata if r['split']in ('train','validation')]
    unavailable={s:sum(r['split']==s and not r['feature_available']for r in eligible)for s in ('train','validation')}
    return dict(metadata_eligible_rows=len(eligible),feature_rows=len(rows),
        unusable_causal_feature_rows_by_split=unavailable,
        all_metadata_original_task_phase_groups={s:len({(tuple(r['task_ids']),r['fragment'],r['step'])for r in eligible if r['split']==s})for s in ('train','validation')},
        usable_feature_task_phase_groups={s:len(groups[s])for s in groups},
        contrast_groups={s:sum(g['contrast']for g in groups[s])for s in groups})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(key,None)
    protocol=json.loads((out/'protocol.json').read_text())
    encoded=json.loads((out/'embedding_manifest.json').read_text())
    if encoded['phase']!='complete_no_pair_fit' or not encoded['unit_norm_finite_passed']:
        raise RuntimeError('Actual frozen encoding is not complete')
    path=out/'fit_manifest.json'
    if path.exists():raise RuntimeError('One fit already attempted; no retry/sign-flip/grid')
    rows=[json.loads(x)for x in (out/'public_features.jsonl').read_text().splitlines()]
    vectors=np.load(out/'all_embeddings.npy').astype(np.float64)
    labels=np.full(len(rows),-1,dtype=np.int8)
    for item in map(json.loads,(out/'labels_separate.jsonl').open()):
        if item['feature_id']is not None and item['valid'] and item['label']in(0,1):
            labels[item['feature_id']]=item['label']
    groups={s:contrast_groups(rows,labels,s)for s in ('train','validation')}
    # Retain only actual training rows in the objective's independent array.
    train_indices=np.array([i for i,r in enumerate(rows)if r['split']=='train'],dtype=np.int64)
    training_vectors=vectors[train_indices]
    remap={int(old):i for i,old in enumerate(train_indices)}
    train_groups=[dict(g, positive=np.array([remap[int(i)]for i in g['positive']],dtype=np.int64),
        negative=np.array([remap[int(i)]for i in g['negative']],dtype=np.int64))for g in groups['train']]
    config=protocol['training'];report=dict(pid=os.getpid(),started_at=stamp(),phase='one_fixed_pair_fit',
        actor_API_VM_calls=0,neural_weights_updated=False,service_changed=False,
        train_contrast_only_loss=True,validation_rows_in_objective=0,
        fit_count=1, optimizer=config, coverage=coverage(out,rows,groups),
        diagnostic_optimization_trace_only=[])
    def save():report['updated_at']=stamp();path.write_text(json.dumps(report,indent=2)+'\n')
    save()
    if not any(g['contrast']for g in train_groups):
        report.update(phase='not_fit_no_verified_training_contrast',finished_at=stamp());save();return
    fun=lambda theta:objective(theta,training_vectors,train_groups,l2=config['l2'])
    started=time.perf_counter();iteration=0
    def callback(theta):
        nonlocal iteration
        iteration+=1
        loss,gradient=fun(theta)
        report['diagnostic_optimization_trace_only'].append(dict(iteration=iteration,loss=loss,
            gradient_max_abs=float(abs(gradient).max()),seconds=time.perf_counter()-started))
        if iteration==1 or iteration%20==0:save()
    result=minimize(fun,np.zeros(vectors.shape[1]),jac=True,method='L-BFGS-B',callback=callback,
        options=dict(maxiter=config['maxiter'],ftol=config['ftol'],gtol=config['gtol']))
    theta=result.x;np.savez(out/'frozen_verified_pair_ranking_not_deployed.npz',theta=theta)
    scores=vectors@theta
    split=json.loads((out/'metadata_only_split.json').read_text())
    validation_clusters={v['canonical_group']for v in split['task_mapping'].values()if v['split']=='validation'}
    diagnostics={}
    for name,g in groups.items():
        metrics=group_metrics(scores,g)
        contrast=[r for r in metrics if r['pair_AUC']is not None]
        diagnostics[name]=dict(task_phase_group_metrics=metrics,contrast_groups=len(contrast),
            single_label_or_NULL_groups=len(metrics)-len(contrast),
            macro_task_phase_pair_AUC=float(np.mean([r['pair_AUC']for r in contrast]))if contrast else None,
            instruction_only_macro_AUC=.5 if contrast else None)
    boot=whole_task_bootstrap(diagnostics['validation']['task_phase_group_metrics'],validation_clusters,
        seed=protocol['validation']['bootstrap_seed'],draws=protocol['validation']['bootstrap_draws'])
    predictions=[dict(feature_id=r['feature_id'],task=r['task'],fragment=r['fragment'],step=r['step'],
        split=r['split'],potential=float(scores[i]))for i,r in enumerate(rows)]
    (out/'frozen_pair_predictions.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in predictions))
    report.update(phase='one_fixed_pair_fit_complete',finished_at=stamp(),
        optimizer_success=bool(result.success),optimizer_message=str(result.message),
        iterations=int(result.nit),objective=float(result.fun),gradient_max_abs=float(abs(result.jac).max()),
        optimizer_seconds=time.perf_counter()-started,theta_L2_norm=float(np.linalg.norm(theta)),
        diagnostics=diagnostics,validation_whole_task_bootstrap=boot,
        source_weights_deployed=False,validation_used_for_refit=False,sign_flip=False,
        interpretation='Ranking of historical joint(prefix3,action4) conditional verified outcomes; not same-prefix causal action Q/current Q or fair agent gain')
    save()
    print(json.dumps(dict(manifest=str(path),optimizer_success=report['optimizer_success'],
        validation_macro_pair_AUC=diagnostics['validation']['macro_task_phase_pair_AUC'],bootstrap=boot)),flush=True)


if __name__=='__main__':main()
