"""Concrete remaining-seven configs for review only, no actor/VM/API launch."""
import copy,json
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
from scripts.paired_midpoint_collection_support import ROOT,TRANSPORT_REFILL_PROTOCOL,load_collection,native_control_proof,task_and_split,cache_record,resource_canary
from scripts.paired_external_collection_support import external_configuration as base_configuration,LOW_RESOURCE_INITIAL_HEAD_PROTOCOL
PROTOCOL=ROOT/'artifacts/paired_training_cohort8_midpoint_piM_L8192_fixed8_continuation_protocol_20261012.json'
REPORT=ROOT/'artifacts/paired_midpoint_fixed8_continuation_prelaunch_round26_20261012.json'
CONFIGS=ROOT/'artifacts/paired_midpoint_fixed8_continuation_review_configs_round26_20261012'

def main():
    parent=json.loads(TRANSPORT_REFILL_PROTOCOL.read_text())
    prior_manifest=json.loads((ROOT/'artifacts/paired_selection_training_manifest_20261012.json').read_text())
    midpoint_launch=json.loads((ROOT/'artifacts/paired_midpoint_first_c19_endpoint_refill1_launch_round25_20261012.json').read_text())
    first=[]
    for role in midpoint_launch['roles']:
        directory=Path(role['trial_namespace'])/role['trial_name'];c=json.loads((directory/'collection.json').read_text())
        if not c.get('midpoint_pair_validity',{}).get('valid')or not c.get('native_trial_cleanup_log_evidence',{}).get('session_deleted'):raise RuntimeError('First native midpoint pair and actual cleanup must complete before preparing continuation')
        first.append(dict(role=role['role'],directory=str(directory),midpoint_valid=True,raw_rewards=c['midpoint_pair_validity']['raw_official_labels'],aggregate_returned_tokens=c['aggregate_returned_tokens']))
    p=copy.deepcopy(parent);p.update(at=datetime.now(timezone.utc).isoformat(),protocol_parent=str(TRANSPORT_REFILL_PROTOCOL),
        protocol_version='round26_midpoint_piM_L8192_fixed8_remaining7_v1',
        trial_namespace=str(ROOT/'artifacts/paired_midpoint_collection_L8192_fixed8_continuation_round26_20261012'),
        actor_launch_authorized=False,requested_remaining_tasks=[r['task']for r in parent['rows'][1:]],
        original8_group_order=[r['task']for r in parent['rows']],completed_first_c19_pairs=first,
        continuation_decision='Complete the originally fixed eight groups after c19 pipeline validation. First two midpoint outcomes are now known; remaining seven have no midpoint actor/label, no favorable task selection or retry.',
        native_pause_control_proof_scope='generic_docker_control_capability_same_actual_CPU_memory',
        native_pause_control_reuse='Completed c19 proof demonstrates Docker/SDK helper process pause+settle+resume on the same actual CPU/memory. It is NOT the same image/task proof for the remaining tasks. Each remaining task must pass its OWN exact-cache initial filesystem/shell/resource canary; each real pair must prove its OWN awaited pause/resume/control before labels fit.',
        concurrent_model_pairs=2,model_slots_per_pair=2,max_slots_per_model_endpoint=4,
        admission='Native task cache/canary readiness before shared model acquire2; independent per-model admission in original group order, up to two active pairs per prior, combined actual registry cap4 with original actors/Skills. No live actor restart.',
        no_c19_repeat=True,no_heldout=True,automatic_retry=False,
        supervision_weights='Whole original8 task groups, per-model each task1/8 and eachrole1/16; missingmidnull retained, do not renormalize only remaining7 or available rows.',
        next_step='Root review actual14 configs/cache/canary/genericcontrol scope, then separate explicit authorization before any remaining-task driver.')
    if PROTOCOL.exists():
        p=json.loads(PROTOCOL.read_text())
    else:PROTOCOL.write_text(json.dumps(p,ensure_ascii=False,indent=2)+'\n')
    CONFIGS.mkdir(parents=True,exist_ok=True);records=[]
    for row in p['rows'][1:]:
        old=next(r for r in prior_manifest['rows']if r['stratum']=='L8192'and r['model']=='Qwen/Qwen3.6-35B-A3B'and r['task']==row['task'])
        old_collection=json.loads((Path(old['directory'])/'collection.json').read_text())
        for prior in p['model_priors']:
            role=prior['role'];name=f"tmax-piM-L8192-{row['task']}-{role.lower()}-remaining7-round26-20261012"
            args=SimpleNamespace(api_base=p['model_endpoints'][role],name=name,task_root=Path(row['task_path']).parent,task=row['task'],native_image_cache=Path(old_collection['native_cache_record']).parent,
                compiled_guide=ROOT/'data/tmax_cohort16_guide_compile_20261011/compiled_experiences.json',resource_canary=Path(old_collection['resource_canary']),protocol=PROTOCOL,
                split='training',fit_allowed=True,model=prior['model'],tokenizer=prior['tokenizer'],seed=p['fixed_seed'],head_barrier=True,capture_batches=0,prepare_only=True)
            task,split=task_and_split(args.task_root,args.task,args.split,args.fit_allowed,PROTOCOL)
            cache_path,cache=cache_record(task,args.native_image_cache);canary=resource_canary(task,cache_path,args.resource_canary,0)
            generic=native_control_proof(p,canary)
            original=copy.copy(args);original.protocol=LOW_RESOURCE_INITIAL_HEAD_PROTOCOL
            cfg=base_configuration(original,task);cfg['agent']['import_path']='paired_midpoint_charge_collection:ChargeAuditedMidpointCollector';cfg['agent']['kwargs']['midpoint_barrier_enabled']=True;cfg['trials_dir']=p['trial_namespace'];load_collection(p)
            path=CONFIGS/(name+'.json');path.write_text(json.dumps(cfg,indent=2)+'\n')
            argv=['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python','-m','scripts.run_paired_midpoint_guide_collection']
            for key in ('api_base','name','task_root','task','native_image_cache','compiled_guide','resource_canary','protocol','split','model','tokenizer','seed'):argv.extend(['--'+key.replace('_','-'),str(getattr(args,key))])
            argv.extend(['--fit-allowed','--head-barrier','--capture-batches','0'])
            records.append(dict(task=args.task,group=row['public_instruction_group'],role=role,model=args.model,endpoint=args.api_base,
                configuration=str(path),native_cache_record=str(cache_path),native_archive=cache['archive'],native_archive_bytes=cache['archive_bytes'],
                own_initial_fork_canary=str(args.resource_canary),own_task_cache_import_and_cleanup_passed=True,
                actual_canary_resource_profile=canary['original_resources'],generic_pause_control_proof=generic,
                source_snapshot=p['collection_source_snapshot'],argv_after_root_review=argv,actor_calls_started=0))
    snapshot=Path(p['collection_source_snapshot']);source_equal={name:(snapshot/name).read_bytes()==(ROOT/'power_agent'/name).read_bytes()for name in p['collection_source_files']}
    report=dict(at=datetime.now(timezone.utc).isoformat(),passed=len(records)==14 and all(source_equal.values()),protocol=str(PROTOCOL),actor_launch_authorized=p['actor_launch_authorized'],actor_calls=0,VM_calls=0,API_calls=0,heldout_opened=False,
        original_fixed8_order=p['original8_group_order'],completed_first_pairs=first,remaining_configurations=records,
        frozen_actor_collection_source_byte_equal=source_equal,resource_profile=p['collection_resource_profile'],
        native_pause_canary_reused_as_generic_capability_not_task_image=True,actual_each_pair_pause_resume_required_by_final_gate=True,
        actual_concurrency_target='Two pairs per prior at148/16118600, four slots each combined shared cap4; native prep/claim is not four live model RPC actors')
    REPORT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(passed=report['passed'],protocol=str(PROTOCOL),report=str(REPORT),configurations=len(records),actor_calls=0)))
if __name__=='__main__':main()
