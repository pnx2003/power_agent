"""Freeze development-trained potential weights; no actor or heldout evaluation.

This does not provide an online embedding service or a deployable controller.
It fixes the scoring hypothesis before later native/fair-budget evaluation.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from scripts.audit_antisymmetric_potential_learnability import own_features
from scripts.audit_paired_selection_learnability import fit, L2


def freeze(directory, output):
    rows=[json.loads(s) for s in (directory/'input_features.jsonl').read_text().splitlines()]
    labels={r['feature_id']:r for r in map(json.loads,(directory/'frozen_labels.jsonl').read_text().splitlines())}
    values=np.load(directory/'head_embeddings.npy')
    encoder=json.loads((directory/'manifest.json').read_text())
    assert encoder['phase']=='complete_no_selector_fit' and values.shape==(30,2,2560)
    assert all(r['split']=='training' and r['planned_task_weight']==1/8 for r in rows)
    output.mkdir(exist_ok=False)
    models=[]
    for prior in ['Qwen/Qwen3.6-35B-A3B','Qwen/Qwen3.5-35B-A3B']:
        indices=[i for i,r in enumerate(rows) if r['model']==prior and r['resource_stratum']=='L8192']
        groups=[rows[i]['public_instruction_group'] for i in indices]
        assert len(indices)==8 and set(groups)==set(range(8))
        for i in indices:
            for key in ('model','resource_stratum','public_instruction_group','split','planned_task_weight'):
                assert rows[i][key]==labels[rows[i]['feature_id']][key]
        own=np.stack([[own_features(rows[i],values[i,role],role) for role in (0,1)] for i in indices])
        x=own[:,1]-own[:,0]
        t=np.array([labels[rows[i]['feature_id']]['paired_outcome_T'] for i in indices])
        theta,details=fit(x,t,np.full(8,1/8))
        assert details['fitted'] and np.isfinite(theta).all()
        name='q35' if '3.5' in prior else 'q36'
        path=output/(name+'_theta.npy');np.save(path,theta)
        models.append(dict(model=prior,resource_stratum='L8192',coefficients=str(path),
            dimension=len(theta),training_feature_ids=[rows[i]['feature_id'] for i in indices],
            independent_training_groups=8,nonzero_contrast_groups=int(np.count_nonzero(t)),
            optimizer=details,coefficient_norm=float(np.linalg.norm(theta))))
    manifest=dict(at=datetime.now(timezone.utc).isoformat(),source_snapshot=str(directory),
        representation_model=encoder['model'],representation_configuration=encoder['configuration'],
        own_features='L2 normalized 2560-dimensional frozen head embedding followed by own paid_head_cost/8192',
        potential='theta dot own_features',pair_score='potential(secondary)-potential(primary)',
        models=models,L2=L2,task_group_weight=1/8,
        fixed_MH_temperature=1.0,temperature_tuned=False,
        hard_selection_tie='primary when secondary_minus_primary <=0',
        hypothesis_chosen_after_development_labels_observed=True,
        training_only=True,actor_policy_trained=False,heldout_read=False,
        controller_deployed=False,online_embedding_service_implemented=False,
        actor_calls=0,API_model_calls=0,VM_calls=0,
        limitations=['Only two informative independent tasks per prior; Q36 development ranking is negative.',
            'A frozen scorer does not certify calibrated Q or collection-to-solo transport.',
            'Scorer inference, both head generation, environment and full budget baseline costs must be measured.',
            'Actor/fair comparison protocol and native controller review still required before evaluation.'])
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(output=str(output),models=[dict(model=m['model'],dimension=m['dimension'],nonzero_contrast_groups=m['nonzero_contrast_groups']) for m in models],deployed=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--embedding-directory',type=Path,required=True)
    parser.add_argument('--output-directory',type=Path,required=True)
    args=parser.parse_args();freeze(args.embedding_directory,args.output_directory)
