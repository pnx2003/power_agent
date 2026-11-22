"""Independent midpoint collector, usable image and resource-canary gates."""
import argparse,asyncio,importlib.util,json,os,sys,time
from pathlib import Path
sys.path.insert(0,'/cpfs01/pnx/power_agent')
from scripts.paired_midpoint_collection_support import (ROOT,module,PROTOCOL,external_configuration,
    task_and_split,cache_record,resource_canary,midpoint_pair_validity,e67d_verifier_compatibility,protocol_record,native_control_proof)
from dotenv import load_dotenv
from loguru import logger
from harbor.models.trial.config import TrialConfig
from harbor.models.trial.paths import TrialPaths
from harbor.trial.trial import Trial
from harbor.trial.hooks import TrialEvent
from harbor.verifier.factory import VerifierFactory
from scripts.shared_endpoint_actor_reservations import acquire,adopt,release,snapshot,canonical_endpoint

async def run_owned(args):
    protocol=protocol_record(args)
    if not args.prepare_only and (Path(protocol['trial_namespace'])/args.name).exists():
        raise RuntimeError('One pair per model/group: existing midpoint trial namespace is retained; no automatic replay')
    if args.prepare_only:return await main(args)
    role='Q35' if 'Qwen3.5' in args.model else 'Q36'
    token=os.environ.get('PAIRED_'+role+'_RESERVATION_TOKEN')
    if token:
        reservation=next((r for r in snapshot()['reservations'] if r['token']==token),None)
        if reservation:
            if reservation['job']!=args.name or reservation['endpoint']!=canonical_endpoint(args.api_base) or reservation['slots']!=2:
                raise RuntimeError('Transferred paired reservation does not match actual job/model endpoint')
            claim=adopt(token)
        else:
            previous=next((r for r in snapshot()['released'] if r['token']==token),None)
            if not previous or previous['job']!=args.name or previous['endpoint']!=canonical_endpoint(args.api_base) or previous.get('reason')!='explicit_native_not_ready_priority_yield_to_L8192_stratum':
                raise RuntimeError('Missing transferred token has no authorized native-ready capacity-yield history')
            claim=None
            while claim is None:
                claim=acquire(args.api_base,2,args.name,'paired-midpoint-collection')
                if claim is None:await asyncio.sleep(180)
    else:
        existing=next((r for r in snapshot()['reservations'] if r['job']==args.name and r['kind']=='paired-midpoint-collection'),None)
        if existing:
            if existing['endpoint']!=canonical_endpoint(args.api_base) or existing['slots']!=2:raise RuntimeError('Existing paired reservation resource mismatch')
            claim=adopt(existing['token'])
        else:
            claim=None
            while claim is None:
                claim=acquire(args.api_base,2,args.name,'paired-midpoint-collection')
                if claim is None:await asyncio.sleep(180)
    args.actor_reservation=claim
    try:return await main(args)
    finally:release(claim['token'],reason='actual_pair_driver_finished_after_native_trial_finalization')

async def main(args):
    logger.remove();logger.disable('agentbay')
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(key,None)
    os.environ['NO_PROXY']=os.environ.get('NO_PROXY','')+',agentbay.cn-hangzhou.aliyuncs.com,'+args.api_base.split('/')[2].split(':')[0]
    os.environ['no_proxy']=os.environ['NO_PROXY']
    protocol=protocol_record(args)
    task,split=task_and_split(args.task_root,args.task,args.split,args.fit_allowed,args.protocol)
    cache_path,cache=cache_record(task,args.native_image_cache)
    canary=resource_canary(task,cache_path,args.resource_canary,args.capture_batches)
    native_proof=native_control_proof(protocol,canary)
    guide=json.loads(Path(args.compiled_guide).read_text())
    record=next((r for r in guide['records'] if r.get('task')==args.task),None)
    if record is None or record.get('instruction')!=task.instruction:
        raise ValueError('Frozen compiled guide must match the original public task instruction')
    configuration=external_configuration(args,task)
    if args.prepare_only:
        print(json.dumps(dict(configuration=configuration,split=split,cache_record=str(cache_path),
            resource_canary=str(args.resource_canary),native_control_proof=native_proof,actor_calls=0),indent=2));return
    trial=await Trial.create(TrialConfig.model_validate(configuration))
    if trial.task.has_steps:raise RuntimeError('First collector supports single-step task only')
    trial.paths.trial_dir.joinpath('collection-config.json').write_text(json.dumps(configuration,indent=2)+'\n')
    actor=trial.agent
    actor.collection['shared_model_actor_reservation']=getattr(args,'actor_reservation',None)
    actor.collection['resource_stratum']='L8192_piM_K4'
    actor.collection['midpoint_native_control_proof']=native_proof
    actor.collection['collection_source_snapshot']=protocol['collection_source_snapshot']
    actor.collection['verifier_process_compatibility']=e67d_verifier_compatibility(args.task)
    actor.collection.update(task_split=args.split,fit_allowed=False,
        protocol_group_fit_permission=args.fit_allowed,
        public_instruction_group=split['public_instruction_group'],source_protocol=str(args.protocol),
        original_native_image=cache['image'],native_cache_record=str(cache_path),
        resource_canary=str(args.resource_canary),label_target=protocol['label_target'],
        budget_target_scope='New pi_M bridge and positive common bMid auxiliary dual guide tails',
        fit_target_resources='Initial shared head costs, M=floor(b0/2) bridge limits, then used_i+bMid with original absolute deadline',
        can_claim_shared_budget_gain=False,
        fit_permission_blocker='Actual midpoint/context/resources/control/official gates pending; no deployed selector',
        fair_search_gain_claim=False)
    original_finalize=trial._finalize
    async def finalize():
        try:await actor.cleanup_collection()
        finally:await original_finalize()
    trial._finalize=finalize
    async def secondary_verify(event):
        if actor._secondary_container is None:return
        if not actor.collection.get('both_actors_done'):raise RuntimeError('Verifier entered before both actor stops')
        environment=trial.agent_environment
        original_container=environment._container_name;original_paths=trial.paths;original_envpaths=environment.trial_paths
        secondary_paths=TrialPaths(original_paths.trial_dir/'secondary');secondary_paths.mkdir()
        actor.collection['verifier_start_after_both_actor_stop']=True
        actor.collection['first_verifier_start_monotonic']=time.monotonic();actor._collection_save()
        try:
            environment._container_name=actor._secondary_container;trial.paths=secondary_paths;environment.trial_paths=secondary_paths
            plan=trial._network_plan(None)
            with environment.with_default_user(trial.task.config.verifier.user):
                verifier=VerifierFactory.create_verifier_from_config(trial.config.verifier,
                    task=trial.task,trial_paths=secondary_paths,environment=environment,
                    override_env=trial.config.verifier.env or None,logger=trial.logger,
                    verifier_env=None,step_name=None)
                async with trial._phase_network_policy(environment,baseline_policy=plan.agent_env_baseline,phase_policy=plan.verifier_phase):
                    with trial._log_context('verification',environment,None):
                        result=await asyncio.wait_for(verifier.verify(),timeout=trial._verifier_timeout_sec)
            actor.collection['secondary_verifier_result']=result.model_dump(mode='json')
        except Exception as error:
            actor.collection['secondary_verifier_missing']=f'{type(error).__name__}: {error}'
        finally:
            environment._container_name=original_container;trial.paths=original_paths;environment.trial_paths=original_envpaths
            actor._collection_save()
            await actor.cleanup_collection()
    trial.add_hook(TrialEvent.VERIFICATION_START,secondary_verify)
    print('MIDPOINT_PIPELINE_START',args.name,flush=True)
    result=await trial.run()
    trial_log=trial.paths.trial_dir/'trial.log'
    actor.collection['native_trial_cleanup_log_evidence']=dict(path=str(trial_log),session_deleted=trial_log.exists() and '[agentbay] session deleted' in trial_log.read_text(errors='replace'))
    actor.collection['primary_verifier_result']=result.verifier_result.model_dump(mode='json') if result.verifier_result else None
    actor.collection['primary_exception']=result.exception_info.model_dump(mode='json') if result.exception_info else None
    actor.collection['primary_final_tokens']=actor.returned_budget.used
    actor.collection['primary_final_controller_resources']=module.controller_resources(actor)
    actor.collection['primary_stop_reason']=getattr(actor,'_stop_reason',None)
    actor.collection['primary_sampling_error']=getattr(actor,'_sampling_error',None)
    context=result.agent_result
    actor.collection['primary_all_rpc_usage']={k:getattr(context,k,None) for k in ('n_input_tokens','n_output_tokens','n_cache_tokens','cost_usd')} if context else None
    if actor._secondary_actor is not None:
        actor.collection['aggregate_returned_tokens']=actor.returned_budget.used+actor._secondary_actor.returned_budget.used-actor.collection['prefix_used_tokens']
    actor.collection['task_split']=args.split;actor.collection['fit_allowed']=False
    actor.collection['capture_stop_status']=actor.collection['status']
    if args.head_barrier:
        validity=midpoint_pair_validity(actor.collection,trial.paths.trial_dir,canary)
        actor.collection['midpoint_pair_validity']=validity
        actor.collection['midpoint_supervised_labels']=validity['supervised_labels']
        actor.collection['fit_allowed']=args.fit_allowed and validity['valid']
        actor.collection['status']='completed_with_valid_midpoint_pair' if validity['valid'] else 'completed_without_valid_midpoint_pair'
        actor.collection['fit_permission_blocker']=None if actor.collection['fit_allowed'] else ('Heldout group cannot fit' if validity['valid'] else 'Per-pair validity gates failed')
    else:
        actor.collection['status']='completed_with_mechanism_pair' if actor.collection.get('secondary_actor_done') else 'completed_without_pair'
    actor._collection_save()
    print('MIDPOINT_PIPELINE_END',json.dumps(dict(name=args.name,status=actor.collection['status'],fit_allowed=actor.collection['fit_allowed'],raw_official_labels=validity['raw_official_labels'],supervised_labels=validity['supervised_labels'],aggregate_returned_tokens=actor.collection.get('aggregate_returned_tokens'),trial=str(trial.paths.trial_dir))),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--api-base',required=True)
    parser.add_argument('--name',required=True)
    parser.add_argument('--task-root',type=Path,required=True)
    parser.add_argument('--task',required=True)
    parser.add_argument('--native-image-cache',type=Path,required=True)
    parser.add_argument('--compiled-guide',type=Path,required=True)
    parser.add_argument('--resource-canary',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,default=PROTOCOL)
    parser.add_argument('--split',choices=('training','heldout'),required=True)
    parser.add_argument('--fit-allowed',action=argparse.BooleanOptionalAction,required=True)
    parser.add_argument('--model',default='openai/Qwen/Qwen3.6-35B-A3B')
    parser.add_argument('--tokenizer',default='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B')
    parser.add_argument('--seed',type=int,default=2026101991)
    parser.add_argument('--head-barrier',action='store_true',required=True,help='Required initial pi_H barrier, followed by the distinct pi_M K4 bridge')
    parser.add_argument('--capture-batches',type=int,choices=(0,4),default=0)
    parser.add_argument('--prepare-only',action='store_true')
    asyncio.run(run_owned(parser.parse_args()))
