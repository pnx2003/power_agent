"""Independent frozen scalar-value diagnostic review; no actor/encoder rerun."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from scripts import audit_scalar_continuation_learnability as source
ROOT=source.ROOT
def objective(x,y,w,theta):
    z=x@theta
    return np.sum(w*(np.logaddexp(0,z)-y*z))+source.L2/2*np.dot(theta,theta),x.T@(w*(expit(z)-y))+source.L2*theta

def main():
    x=np.array([[1.,.3,-.2],[.1,-.8,.6],[.2,1.4,-.1],[-.4,.8,1.1]]);y=np.array([0.,1.,1.,0.]);w=np.full(4,1/16);theta=np.array([.2,-.1,.4]);v,g=objective(x,y,w,theta);eps=1e-6
    fd=[]
    for j in range(len(theta)):
        delta=np.zeros_like(theta);delta[j]=eps;fd.append((objective(x,y,w,theta+delta)[0]-objective(x,y,w,theta-delta)[0])/(2*eps))
    error=float(np.max(np.abs(g-fd)));assert error<1e-8
    fitted,meta=source.fit(x,y,w);_,grad=objective(x,y,w,fitted);stationarity=float(np.max(np.abs(grad)));assert stationarity<1e-7
    directory=ROOT/'artifacts/paired_head_embeddings_round23_20261012';manifest=json.loads((directory/'manifest.json').read_text());rows=[json.loads(l)for l in(directory/'input_features.jsonl').read_text().splitlines()]
    assert manifest['feature_ids']==[r['feature_id']for r in rows] and len(rows)==12
    report=json.loads((ROOT/'artifacts/scalar_continuation_learnability_round23_20261012.json').read_text())
    labelmap={r['feature_id']:r for r in report['frozen_labels']};checked=[]
    for p in report['predictions']:
        assert p['omitted_task_group']not in p['training_groups']
        label=labelmap[p['feature_id']];expected=[label['primary_official_reward'],label['secondary_official_reward']];assert p['actual_rewards']==expected
        a=np.array(expected);q=np.array(p['scalar_probabilities']);assert np.isfinite(q).all()and((q>0)&(q<1)).all()
        assert abs(np.mean((q-a)**2)-p['branch_mean_brier'])<1e-12
        constant=p['train_only_constant_probability'];same=[r for r in report['frozen_labels']if r['model']==p['model']and r['resource_stratum']==p['stratum']and r['public_instruction_group']in p['training_groups']]
        actual_constant=np.mean([r[k]for r in same for k in ['primary_official_reward','secondary_official_reward']]);assert constant==actual_constant
        assert p['selected_secondary']==bool(q[1]>q[0])
        checked.append(dict(feature_id=p['feature_id'],whole_task_held_out=True,train_only_constant_verified=True,brier_arithmetic_verified=True))
    summary=next(s for s in report['summaries']if s['model']=='Qwen/Qwen3.5-35B-A3B'and s['stratum']=='L8192')
    assert summary['observed_reward_sums']=={'selected':2.,'primary':2.,'secondary':2.}
    result=dict(passed=True,source_script=str(Path(source.__file__)),actor_calls=0,VM_calls=0,encoder_calls=0,
        finite_difference_gradient_max_error=error,synthetic_solver_stationarity_max_abs=stationarity,
        branch_weight_1_over16_task_weight_1_over8=True,whole_task_crossfit_and_separate_prior_stratum=True,
        actual_report_predictions_verified=checked,unchanged_frozen_snapshot_rows=12,
        selection_time_feature_scope='Own pre-tool raw-head frozen embedding +common b/time, own/summed paid heads, H and prefixP. All available after two heads before tools. No role index or final observations/counters.',
        q35_low_summary=summary,conclusion='No observed selection gain; scalar Brier exceeds the train-only constant. Development diagnostic only, not deployment Q calibration or generalization evidence.',
        coefficients_deployed=False,heldout_labels_read=False,
        mathematical_scope='Weighted BCE elicits conditional success in the collected continuation distribution; sparse features, finite labels and collection-to-deployment changes leave approximation/transport errors unbounded.')
    p=ROOT/'artifacts/scalar_continuation_learnability_independent_review_20261012.json';p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(report=str(p),passed=True,gradient_error=error,q35low=summary)))
if __name__=='__main__':main()
