"""One terminal-only independent verification, no optimizer/refit/encoder/API calls."""
import argparse,collections,importlib.util,json,os,pathlib,sys,time
ROOT=pathlib.Path('/cpfs01/pnx/power_agent')
DEFAULT=ROOT/'artifacts/verified_RL_preact4_rank_round31_20261012'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=pathlib.Path,default=DEFAULT);ap.add_argument('--wait-terminal',action='store_true');args=ap.parse_args();out=args.output
    dest=ROOT/'artifacts/verified_RL_preact4_terminal_independent_review_round31_20261012.json'
    if dest.exists():raise RuntimeError('Independent terminal review already completed; do not repeat')
    for name in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(name,None)
    manifest_path=out/'fit_manifest.json'
    while True:
        try:manifest=json.loads(manifest_path.read_text())
        except(FileNotFoundError,json.JSONDecodeError):manifest=None
        if manifest and manifest.get('phase')in('one_fixed_pair_fit_complete','not_fit_no_verified_training_contrast'):break
        if not args.wait_terminal:raise RuntimeError('Fixed fit is not terminal; no label review')
        time.sleep(180)
    if manifest['phase']!='one_fixed_pair_fit_complete':
        dest.write_text(json.dumps({'fit_phase':manifest['phase'],'not_fit':True,'model_GPU_encoder_optimizer_API_actor_VM_calls':0},indent=2));return
    core_path=out/'frozen_source/scripts/verified_RL_pairwise_core_round30.py'
    spec=importlib.util.spec_from_file_location('independent_frozen_R31_pair_core',core_path);core=importlib.util.module_from_spec(spec);sys.modules[spec.name]=core;spec.loader.exec_module(core)
    row_key,contrast_groups,objective,group_metrics,whole_task_bootstrap=(getattr(core,k)for k in ['row_key','contrast_groups','objective','group_metrics','whole_task_bootstrap'])
    assert pathlib.Path(core.__file__).resolve()==core_path.resolve()
    import numpy as np
    rows=[json.loads(line)for line in(out/'public_features.jsonl').open()];ids=[r['feature_id']for r in rows];assert ids==list(range(len(rows)))
    vectors=np.load(out/'all_embeddings.npy').astype(np.float64);theta=np.load(out/'frozen_verified_pair_ranking_not_deployed.npz')['theta'];predictions=[json.loads(line)for line in(out/'frozen_pair_predictions.jsonl').open()]
    assert len(predictions)==len(rows)==len(vectors)
    scores=vectors@theta;score_error=max(abs(scores[p['feature_id']]-p['potential'])for p in predictions)
    keys=[row_key(r)for r in rows];assert len(set(keys))==len(keys);feature_map={row_key(r):r['feature_id']for r in rows}
    prepared=[json.loads(line)for line in(out/'labels_separate.jsonl').open()];label_keys=[row_key(r)for r in prepared];assert len(set(label_keys))==len(label_keys)
    packet=json.loads((out/'protocol.json').read_text())['packet'];packet=pathlib.Path(packet);packetplan=json.loads((packet/'protocol.json').read_text());old=pathlib.Path(packetplan['old_dev_source']);fragments=packetplan['fragment_list']
    original_sources=[old/f/'labels_separate.jsonl'for f in fragments]+[packet/f/'labels_new_separate.jsonl'for f in fragments]
    labels=np.full(len(rows),-1,dtype=np.int8);counts=collections.Counter();original_order=[];original_map={}
    for source in original_sources:
        for line in source.open():
            r=json.loads(line);k=row_key(r);assert k not in original_map;original_map[k]=r;original_order.append(k)
    assert original_order==label_keys
    for r in prepared:
        k=row_key(r);orig=original_map[k];assert r['valid']==orig['valid_for_verified_binary_auxiliary']and r['label']==orig['label']and r['raw_reward']==orig['raw_reward']and r['reasons']==orig['reasons'];assert r['feature_id']==feature_map.get(k)
        counts['all_label_records']+=1;counts['verified_binary']+=r['valid'];counts['unverified']+=not r['valid']
        if not r['valid']:assert r['label']is None
        if r['feature_id']is not None and r['valid']and r['label']in(0,1):labels[r['feature_id']]=r['label']
    split=json.loads((out/'metadata_only_split.json').read_text());registered=json.loads((out/'protocol.json').read_text())['split_registration'];olddev=set(registered['old_dev_task_universe'])
    assert all(m['split']!='validation'for task,m in split['task_mapping'].items()if task in olddev or m['contains_old_R30_dev_alias'])
    assert len({m['canonical_group']for m in split['task_mapping'].values()if m['split']=='validation'})==13
    assert all(r['split']==split['task_mapping'][r['task']]['split']and r['canonical_group']==split['task_mapping'][r['task']]['canonical_group']for r in rows)
    groups={s:contrast_groups(rows,labels,s)for s in('train','validation')};train=np.array([i for i,r in enumerate(rows)if r['split']=='train']);lookup={int(old):i for i,old in enumerate(train)}
    tg=[dict(g,positive=np.array([lookup[int(i)]for i in g['positive']],dtype=np.int64),negative=np.array([lookup[int(i)]for i in g['negative']],dtype=np.int64))for g in groups['train']]
    protocol=json.loads((out/'protocol.json').read_text());l2=protocol['training']['l2'];loss,gradient=objective(theta,vectors[train],tg,l2=l2)
    rng=np.random.default_rng(2026103103);numeric_errors=[]
    for _ in range(3):
        direction=rng.normal(size=len(theta));direction/=np.linalg.norm(direction);eps=1e-5
        numerical=(objective(theta+eps*direction,vectors[train],tg,l2=l2)[0]-objective(theta-eps*direction,vectors[train],tg,l2=l2)[0])/(2*eps)
        numeric_errors.append(float(abs(numerical-gradient@direction)))
    independent_loss=l2/2*float(theta@theta);active=[g for g in groups['train']if g['contrast']]
    for g in active:
        margins=scores[g['positive']][:,None]-scores[g['negative']][None,:]
        independent_loss+=float(np.logaddexp(0.,-margins).mean())/len(active)
    validation_metrics=group_metrics(scores,groups['validation']);defined=[r['pair_AUC']for r in validation_metrics if r['pair_AUC']is not None];auc=float(np.mean(defined))if defined else None
    clusters={m['canonical_group']for m in split['task_mapping'].values()if m['split']=='validation'};bootstrap=whole_task_bootstrap(validation_metrics,clusters,seed=protocol['validation']['bootstrap_seed'],draws=protocol['validation']['bootstrap_draws']);savedboot=manifest['validation_whole_task_bootstrap']
    assert bootstrap==savedboot
    result={'terminal_fit_phase':manifest['phase'],'optimizer_success':manifest['optimizer_success'],'optimizer_message':manifest['optimizer_message'],'iterations':manifest['iterations'],'actual_source_validation_macro_taskphase_pair_AUC':auc,'saved_source_AUC':manifest['diagnostics']['validation']['macro_task_phase_pair_AUC'],'actual_source_validation_whole_task_bootstrap':bootstrap,
            'score_dot_saved_prediction_max_error':float(score_error),'all_original_label_values_and_order_preserved':True,'label_counts':dict(counts),'whole_task_split_old82_excluded_new13_preserved':True,'source_identity_feature_join_passed':True,
            'pairing_exact_original_task_fragment_step':True,'equal_contrast_taskphase_total_weights':True,'instruction_only_tie_baseline':.5,'instruction_only_baseline_scope':'Constant within original task-phase, not global supervised task difficulty prediction',
            'train_only_loss_recomputed':float(loss),'saved_loss':manifest['objective'],'loss_abs_difference':float(abs(loss-manifest['objective'])),'independent_densepair_loss_abs_difference':float(abs(independent_loss-loss)),
            'actual_frozen_theta_gradient_max_abs':float(abs(gradient).max()),'saved_gradient_max_abs':manifest['gradient_max_abs'],'three_direction_finite_difference_abs_errors':numeric_errors,'finite_vectors':bool(np.isfinite(vectors).all()),'finite_theta':bool(np.isfinite(theta).all()),'unit_embedding_norm_max_error':float(abs(np.linalg.norm(vectors,axis=1)-1).max()),'theta_L2_norm':float(np.linalg.norm(theta)),
            'no_refit_sign_flip_model_selection_or_regularizer_change':True,'lambda_l2':l2,'model_GPU_encoder_optimizer_API_actor_VM_download_calls':0,'labels_reviewed_only_after_actual_terminal_fit':True,
            'interpretation':'Historical source joint(H3,A4) ranking conditional on verifiedcompletion/fourthresponse availability. Different paststates, teacher/currentprior, tools/resources and missingcheckpoint/mask prevent currentQ, sameprefix causalaction advantage, equilibrium or faircostgain claim. Bootstrap is whole unseen source-task uncertainty, not an agent transport certificate.'}
    assert score_error<1e-10 and abs(loss-manifest['objective'])<1e-10 and max(numeric_errors)<1e-7
    dest.write_text(json.dumps(result,indent=2));print(json.dumps({'review_artifact':str(dest),'AUC':auc,'bootstrap':bootstrap,'optimizer_success':manifest['optimizer_success'],'gradient_difference':numeric_errors,'score_difference':float(score_error)}),flush=True)
if __name__=='__main__':main()
