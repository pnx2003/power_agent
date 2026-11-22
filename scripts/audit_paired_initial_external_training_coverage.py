"""Offline fixed-cohort coverage, keeping all planned groups and equal outcomes."""
import argparse,json
from datetime import datetime,timezone
from scripts.paired_external_collection_support import ROOT,INITIAL_HEAD_PROTOCOL,LOW_RESOURCE_INITIAL_HEAD_PROTOCOL
from scripts.audit_paired_initial_external_pilots import audit


def main(resource_stratum='L131072'):
    protocol_path=LOW_RESOURCE_INITIAL_HEAD_PROTOCOL if resource_stratum=='L8192' else INITIAL_HEAD_PROTOCOL
    trial_root=ROOT/('artifacts/paired_external_collection_L8192_20261012' if resource_stratum=='L8192' else 'artifacts/paired_external_collection_20261011')
    protocol=json.loads(protocol_path.read_text())
    model_names=['Qwen/Qwen3.6-35B-A3B','Qwen/Qwen3.5-35B-A3B']
    planned=[dict(task=r['task'],group=r['public_instruction_group'],model=model,
                  split=r['split'],planned_pair_weight=1/8,status='not_completed',raw_labels=None)
             for r in protocol['rows'] if r['split']=='training' for model in model_names]
    by_key={(r['group'],r['model']):r for r in planned}
    for directory in sorted(trial_root.glob('tmax-*-initial-head-*-training-pilot-20261011')):
        path=directory/'collection.json'
        if not path.exists():continue
        data=json.loads(path.read_text())
        if data.get('source_protocol')!=str(protocol_path):continue
        roles=data.get('candidate_seed_roles') or []
        if not roles:continue
        key=(data.get('public_instruction_group'),roles[0]['model'])
        if key not in by_key:continue
        row=by_key[key]
        if 'directory'in row:raise RuntimeError('Multiple actual actor-pair directories for one predeclared group/prior; audit requires explicit attempts, never picks the winning label')
        row.update(directory=str(directory),status=data['status'],head_barrier_status=data.get('head_barrier_status'),
            fit_allowed=data.get('fit_allowed'),raw_labels=[(data.get(k)or{}).get('rewards',{}).get('reward')for k in ['primary_verifier_result','secondary_verifier_result']],
            aggregate_paid_returned_tokens=data.get('aggregate_returned_tokens'),actual_controller_resource_evidence_present='primary_prefix_controller_resources'in data)
        if data['status'].startswith('completed_') and data.get('head_records')and data.get('secondary_public_history'):
            readback=audit(directory);row.update(readback=readback,readback_all_checks_passed=readback['all_checks_passed'],paired_outcome_T=readback['paired_outcome_T'])
    summaries=[]
    for model in model_names:
        rows=[r for r in planned if r['model']==model]
        complete=[r for r in rows if r.get('readback_all_checks_passed')is True]
        summaries.append(dict(model=model,planned_training_pairs=8,independent_completed_task_groups=len(complete),
            equal_valid_pairs=sum(r.get('paired_outcome_T')==0 for r in complete),
            nonzero_valid_pair_targets=sum(r.get('paired_outcome_T')not in [None,0]for r in complete),
            incomplete_or_invalid_planned_pairs=8-len(complete),
            returned_tokens_with_final_accounting=sum(r.get('aggregate_paid_returned_tokens')or 0 for r in rows)))
    report=dict(at=datetime.now(timezone.utc).isoformat(),protocol=str(protocol_path),resource_stratum=resource_stratum,trial_root=str(trial_root),rows=planned,model_summaries=summaries,
        actor_fit_performed=False,heldout_used_for_fit=False,heldout_labels_read=False,
        missing_is_not_failure=True,equal_pairs_kept=True,cost_usd=None,
        scope='Eight planned task groups per model, retained denominators; two model priors are never extra independent task groups or pooled Q. Tokens with incomplete accounting and all VM costs remain unpriced.')
    path=ROOT/('artifacts/paired_L8192_training_coverage_20261012.json' if resource_stratum=='L8192' else 'artifacts/paired_initial_external_training_coverage_20261011.json');path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(report=str(path),model_summaries=summaries)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--resource-stratum',choices=['L131072','L8192'],default='L131072')
    main(parser.parse_args().resource_stratum)
