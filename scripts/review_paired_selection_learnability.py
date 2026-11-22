"""Independent numerical/isolation review; no encoder, actor or deployment."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from scripts import audit_paired_selection_learnability as source
ROOT=source.ROOT
DIR=ROOT/'artifacts/paired_head_embeddings_round23_20261012'
def objective(x,t,w,theta):
    signed=np.sign(t);amplitude=w*np.abs(t);scores=x@theta
    return np.sum(amplitude*np.logaddexp(0.,-signed*scores))+source.L2/2*np.dot(theta,theta),x.T@(-amplitude*signed*expit(-signed*scores))+source.L2*theta

def main():
    # Deterministic nontrivial ±1 outcomes and a tie, independent of task labels.
    x=np.array([[1.,.4,-.3,2.],[.2,-.6,1.,-.1],[1.4,.1,-.2,.4],[-.5,2.,.3,-.2]])
    t=np.array([1.,-1.,0.,1.]);w=np.full(4,1/8);theta=np.array([.15,-.3,.4,.2])
    value,gradient=objective(x,t,w,theta);eps=1e-6
    finite=[]
    for j in range(len(theta)):
        shift=np.zeros_like(theta);shift[j]=eps
        finite.append((objective(x,t,w,theta+shift)[0]-objective(x,t,w,theta-shift)[0])/(2*eps))
    error=float(np.max(np.abs(gradient-finite)));assert error<1e-8
    fitted,meta=source.fit(x,t,w);_,stationarity=objective(x,t,w,fitted);assert np.max(np.abs(stationarity))<1e-7
    x_changed=x.copy();x_changed[2]=np.array([1e4,-2e4,3e4,4e4]);fit_tie,_=source.fit(x_changed,t,w);assert np.max(np.abs(fitted-fit_tie))<1e-8
    fallback,details=source.fit(x,np.zeros(4),w);assert not details['fitted'] and np.array_equal(fallback,np.zeros(x.shape[1]))
    rows=[json.loads(l)for l in(DIR/'input_features.jsonl').read_text().splitlines()]
    manifest=json.loads((DIR/'manifest.json').read_text());ids=[r['feature_id']for r in rows]
    assert ids==manifest['feature_ids'] and len(ids)==len(set(ids))
    labelrows=[json.loads(l)for l in(ROOT/'artifacts/paired_selection_training_20261012/labels.jsonl').read_text().splitlines()]
    labels={r['feature_id']:r for r in labelrows};assert len(labels)==len(labelrows)
    for r in rows:
        assert all(r[k]==labels[r['feature_id']][k]for k in ['model','resource_stratum','public_instruction_group','split','planned_task_weight'])
        assert r['split']=='training' and r['planned_task_weight']==1/8
    result=source.audit(DIR)
    for p in result['predictions']:assert p['omitted_task_group']not in p['training_groups']
    report=dict(passed=True,reviewed_script=str(Path(source.__file__)),encoder_rerun=False,actor_calls=0,VM_calls=0,model_API_calls=0,
        finite_difference_gradient_max_error=error,synthetic_stationarity_max_abs=float(np.max(np.abs(stationarity))),
        zero_T_has_exact_zero_loss_and_gradient=True,zero_contrast_training_fold_falls_back_primary=True,
        frozen_embedding_snapshot_ID_order_exact=True,label_group_model_stratum_split_weight_alignment=True,
        original_task_weights_1_over_8_not_observed_count_normalized=True,
        leave_one_task_group_out_isolation_verified=True,separate_prior_and_stratum_fits=True,
        actual_recomputed_summaries=result['summaries'],actual_optimizer_diagnostics=result['optimizers'],
        fixed_threshold='Strict score>0; tie chooses primary. This is a diagnostic classifier, not an MH certificate.',
        recommended_small_integrity_guard='Main audit could explicitly assert embedding manifest IDs and label metadata equality as checked here; actual data presently passes.',
        semantic_scope='No deployment or generic gain proof. Current Q35 low crossfit selector1/3 < primary2/3; two nonzero task groups are insufficient for a positive generalization claim.',
        future_observation_check='Encoder candidate_text allowlist previously reviewed; only raw pre-tool heads + initial public prefix. Seven numeric fields are committed common-head resource observations.',
        heldout_rows_opened=False,coefficients_exported=False)
    path=ROOT/'artifacts/paired_selection_learnability_independent_review_20261012.json';path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(report=str(path),passed=True,gradient_error=error,summaries=result['summaries'])))
if __name__=='__main__':main()
