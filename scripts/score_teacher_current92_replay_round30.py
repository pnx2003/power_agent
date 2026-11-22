"""Exactly one frozen-theta current replay score; CPU only, no fitting."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path

import numpy as np


def score_pairs(rows,scores,pairs,labels):
    values={(r['pair_id'],r['role']):float(s) for r,s in zip(rows,scores)}
    result=[]
    for pair in pairs:
        y=[labels[(pair['pair_id'],role)] for role in (0,1)]
        assert y==pair['labels']
        s=[values[(pair['pair_id'],role)] for role in (0,1)]
        valid=pair['valid_pair_labels'] is True and all(v in (0,1) for v in y)
        chosen=int(s[1]>s[0]);uniform=(y[0]+y[1])/2 if valid else None
        selected=y[chosen] if valid else None
        contrast=valid and y[0]!=y[1]
        ordering=(.5 if s[0]==s[1] else
                  float((s[1]-s[0])*(y[1]-y[0])>0)) if contrast else None
        result.append(dict(pair,raw_potentials=s,secondary_minus_primary=s[1]-s[0],
            hard_selected_role=chosen,score_tie=s[0]==s[1],recorded_labels=y,
            valid_for_reward_comparison=valid,contrast_order_accuracy=ordering,
            collected_selected_reward=selected,collected_uniform_expected_reward=uniform,
            collected_primary_reward=y[0] if valid else None,
            selected_minus_uniform=selected-uniform if valid else None,
            selected_minus_primary=selected-y[0] if valid else None))
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    out=parser.parse_args().output
    protocol=json.loads((out/'protocol.json').read_text())
    manifest=json.loads((out/'embedding_manifest.json').read_text())
    if manifest.get('phase')!='complete_no_pair_fit' or manifest.get('unit_norm_finite_passed') is not True:
        raise RuntimeError('Original source-compatible encoding not complete')
    path=out/'replay_score_report.json'
    if path.exists() or (out/'score_once_receipt.json').exists():
        raise RuntimeError('Replay already attempted; no refit/sign flip/repeat score')
    rows=[json.loads(s)for s in (out/'public_features.jsonl').read_text().splitlines()]
    vectors=np.load(out/'all_embeddings.npy').astype(np.float64)
    with np.load(out/'frozen_source_theta.npz') as saved:
        theta=saved['theta'].astype(np.float64)
    if len(rows)!=92 or vectors.shape!=(92,2560) or theta.shape!=(2560,):
        raise RuntimeError('Expected frozen source theta and92 newly encoded2560-dimensional vectors')
    if not np.isfinite(theta).all() or not np.isfinite(vectors).all():
        raise RuntimeError('Nonfinite frozen replay input')
    # Scores are determined and persisted before reading previously-seen labels.
    scores=vectors@theta
    predictions=[dict(feature_id=r['feature_id'],pair_id=r['pair_id'],role=r['role'],
                      potential=float(s)) for r,s in zip(rows,scores)]
    with (out/'score_once_receipt.json').open('x') as target:
        target.write(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),rows=92,
            fit_calls=0,theta_sign=1,labels_already_seen=True))+'\n')
    with (out/'fixed_potential_predictions.jsonl').open('x') as target:
        target.write(''.join(json.dumps(r)+'\n' for r in predictions))
    labels={(r['pair_id'],r['role']):r['label'] for r in map(json.loads,(out/'labels_separate.jsonl').read_text().splitlines())}
    scored=score_pairs(rows,scores,protocol['pair_records'],labels)
    frozen_contrasts=protocol['frozen_contrast_pairs']
    assert [r['pair_id']for r in scored if r['contrast']]==frozen_contrasts
    summaries=[]
    for key in sorted({(r['family'],r['resource_stratum'],r['model'])for r in scored}):
        subset=[r for r in scored if (r['family'],r['resource_stratum'],r['model'])==key]
        valid=[r for r in subset if r['valid_for_reward_comparison']]
        contrasts=[r for r in valid if r['contrast']]
        gains={name:sum(r[name]for r in valid) for name in
            ('collected_selected_reward','collected_uniform_expected_reward','collected_primary_reward',
             'selected_minus_uniform','selected_minus_primary')}
        summaries.append(dict(family=key[0],resource_stratum=key[1],model=key[2],
            planned_pairs=8,archived_pairs=len(subset),valid_pairs=len(valid),
            absent_pairs=8-len(subset),NULL_pair_labels=sum(not r['valid_for_reward_comparison']for r in subset),
            contrast_pairs=len(contrasts),contrast_unique_tasks=len({r['task']for r in contrasts}),
            contrast_pair_order_accuracy=float(np.mean([r['contrast_order_accuracy']for r in contrasts]))if contrasts else None,
            collected_reward_sums=gains,
            valid_pair_means={k:v/len(valid) if valid else None for k,v in gains.items()},
            fixed8_known_contributions={k:v/8 for k,v in gains.items()},
            fixed8_final_mean={k:v/8 for k,v in gains.items()}if len(valid)==8 else None,
            interpretation='Policy-specific retrospective collected outcomes; no executable/fairK1 gain'))
    contrasts=[r for r in scored if r['contrast']]
    report=dict(at=datetime.now(timezone.utc).isoformat(),phase='one_frozen_theta_replay_scored',
        protocol=str(out/'protocol.json'),theta=str(out/'frozen_source_theta.npz'),
        source_theta_provenance=json.loads((out/'launch_once.json').read_text()),
        encoder_manifest=str(out/'embedding_manifest.json'),source_renderer_new_encoding=True,
        score_sign=1,fit_calls=0,API_VM_calls=0,source_theta_changed=False,
        labels_already_seen=True,independent_confirmation=False,
        rows92=92,scored_pairs=len(scored),NULL_branch_labels=sum(v is None for v in labels.values()),
        contrast_pairs=contrasts,unique_contrast_tasks=sorted({r['task']for r in contrasts}),
        summaries=summaries,all_pairs=scored,
        seven_pair_binomial_or_IID_interval=None,
        local_encoding_USD=None,physical_encoding_time_and_truncation_in_manifest=True,
        target_limit='pi_H branch-own K1 continuation and pi_M bridge/K4 pause-wait/bMid tails with after-both grading. UnknownK1clock and missingK4labels retained; not future fixedbudget K1 mu or faironlinegain.')
    with path.open('x') as target:
        target.write(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(report=str(path),phase=report['phase'],contrast_pairs=len(contrasts),
                         task_clusters=len(report['unique_contrast_tasks']))),flush=True)


if __name__=='__main__':
    main()
