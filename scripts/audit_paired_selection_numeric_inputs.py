"""Pre-decision numeric/resource and saved representation readback; no labels."""
import json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from scripts.prepare_paired_head_embeddings import candidate_text
ROOT=Path(__file__).resolve().parents[1]

def main():
    rows=[json.loads(x)for x in (ROOT/'artifacts/paired_selection_training_20261012/features.jsonl').read_text().splitlines()]
    inspected=[]
    for row in rows:
        r=row['selection_time_resources'];p=r['prefix_used_tokens'];limit=r['original_token_limit'];cost=[h['paid_returned_tokens']for h in row['heads']];overhead=r['scorer_returned_tokens'];b=limit-p-sum(cost)-overhead
        branches=r['branch_resource_states'];head_times=[h['captured_monotonic']for h in row['heads']]
        checks=dict(initial_prefix_empty=row['public_initial_prefix']['turns']==[]and p==0,
            H_exact=r['head_cap']==min(8192,(limit-p-overhead)//2),
            both_costs_within_H=all(0<=c<=r['head_cap']for c in cost),common_b=b==r['common_remaining_tokens']and b>=0,
            barrier_branch_used_matches_prefix_plus_head=all(branches[i]['used']==p+cost[i]for i in [0,1]),
            both_limits_match_used_plus_b=all(branches[i]['limit']==branches[i]['used']+b and branches[i]['remaining']==b for i in [0,1]),
            original_absolute_deadline_preserved=r['original_deadline']==r['common_absolute_deadline'],
            actual_remaining_time_matches_barrier=abs(r['common_remaining_seconds']-max(0,r['original_deadline']-r['head_barrier_monotonic']))<1e-6,
            head_captured_before_barrier=all(t<=r['head_barrier_monotonic']for t in head_times),
            no_scorer=r['scorer_present']is False and overhead==0,
            no_final_controller_exported=not any('final_controller'in k for k in r),
            no_mutable_profile_aggregate_exported='enforced_branch_profiles'not in r)
        inspected.append(dict(feature_id=row['feature_id'],model=row['model'],stratum=row['resource_stratum'],P=p,L=limit,H=r['head_cap'],head_costs=cost,O=overhead,b=b,
            branch_limits=[s['limit']for s in branches],remaining_seconds=r['common_remaining_seconds'],
            prefix_controller_snapshot_present=all(r.get(k)is not None for k in ['primary_prefix_controller_resources','secondary_prefix_controller_resources']),
            barrier_controller_snapshot_present=r.get('head_barrier_controller_resources')is not None,
            checks=checks,all_checks_passed=all(checks.values())))
    folder=ROOT/'artifacts/paired_head_embeddings_20261012';manifest=json.loads((folder/'manifest.json').read_text());snapshot=[json.loads(x)for x in (folder/'input_features.jsonl').read_text().splitlines()]
    values=np.load(folder/'head_embeddings.npy',allow_pickle=False);current={r['feature_id']:r for r in rows}
    snapshot_checks=[]
    for i,row in enumerate(snapshot):
        actual=current.get(row['feature_id']);same_text=actual is not None and all(candidate_text(actual,actual['heads'][j])==candidate_text(row,row['heads'][j])for j in [0,1])
        snapshot_checks.append(dict(array_row=i,feature_id=row['feature_id'],join_by_feature_id_required=True,saved_representation_text_matches_current_features=same_text,
            candidate_cosine=float(np.dot(values[i,0],values[i,1])),vector_norms=np.linalg.norm(values[i],axis=-1).tolist()))
    report=dict(at=datetime.now(timezone.utc).isoformat(),feature_rows=inspected,saved_embedding_rows=snapshot_checks,
        numerical_checks_passed=all(r['all_checks_passed']for r in inspected),embedding_shape=list(values.shape),
        embedding_shape_matches_frozen_ids=values.shape==(len(snapshot),2,2560)and manifest['feature_ids']==[r['feature_id']for r in snapshot],
        embedding_finite=bool(np.isfinite(values).all()),embedding_unit_norms=bool(np.allclose(np.linalg.norm(values,axis=-1),1,atol=1e-5)),
        all_embedded_texts_match_current_features=all(r['saved_representation_text_matches_current_features']for r in snapshot_checks),
        label_files_opened=False,heldout_opened=False,new_actor_calls=0,new_VM_calls=0,new_representation_inference_calls=0,selector_fit=False,
        missing_snapshot_policy='Retain null historical barrier counters; checkpoint counters are not silently relabelled as barrier counters. Model/stratum identities remain separate.')
    path=ROOT/'artifacts/paired_selection_numeric_input_audit_20261012.json';path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(report=str(path),features=len(rows),numerical_pass=report['numerical_checks_passed'],embedding_shape=report['embedding_shape'],exact_text_pass=report['all_embedded_texts_match_current_features'])))

if __name__=='__main__':main()
