"""One predeclared TB task pair for mechanism validation only, never critic fit."""
import argparse,asyncio,importlib.util,json,os,sys,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent')
FROZEN=ROOT/'artifacts/research_action_boundary_v2_source_20261011'
sys.path.insert(0,str(FROZEN));sys.path.insert(1,'/cpfs01/pnx/terminal-bench-2-1')
spec=importlib.util.spec_from_file_location('paired_guide_collection',ROOT/'power_agent/paired_guide_collection.py')
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
from dotenv import load_dotenv
from loguru import logger
from harbor.models.trial.config import TrialConfig
from harbor.models.trial.paths import TrialPaths
from harbor.trial.trial import Trial
from harbor.trial.hooks import TrialEvent
from harbor.verifier.factory import VerifierFactory

async def main(args):
    logger.remove();logger.disable('agentbay')
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    os.environ['NO_PROXY']=os.environ.get('NO_PROXY','')+',agentbay.cn-hangzhou.aliyuncs.com,'+args.api_base.split('/')[2].split(':')[0]
    os.environ['no_proxy']=os.environ['NO_PROXY']
    canary=json.loads((ROOT/'artifacts/paired_guide_native_fork_20261011/report.json').read_text())
    if not canary.get('passed') or not canary.get('cleanup_complete'):raise RuntimeError('Native fork canary not passed and cleaned')
    template=json.loads((ROOT/'artifacts/research-v8b-guide-vulnerable-secret-seed2026108800-remote148-20261011.json').read_text())
    agent=template['agents'][0];agent['import_path']='paired_guide_collection:PairedGuideCollector'
    agent['kwargs']['api_base']=args.api_base;agent['kwargs']['sampling_budget_sec']=3600.0
    agent['kwargs']['sampling_seed']=2026101991
    configuration=dict(task=dict(path='/cpfs01/pnx/terminal-bench-2-1/tasks/distribution-search'),
        trial_name=args.name,trials_dir=str(ROOT/'artifacts/paired_guide_collection_20261011'),
        agent=agent,environment=template['environment'],verifier=template['verifier'],
        timeout_multiplier=1.0,environment_build_timeout_multiplier=10.0)
    trial=await Trial.create(TrialConfig.model_validate(configuration))
    if trial.task.has_steps:raise RuntimeError('First collector supports single-step task only')
    trial.paths.trial_dir.joinpath('collection-config.json').write_text(json.dumps(configuration,indent=2)+'\n')
    actor=trial.agent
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
    print('PAIR_PIPELINE_START',args.name,flush=True)
    result=await trial.run()
    actor.collection['primary_verifier_result']=result.verifier_result.model_dump(mode='json') if result.verifier_result else None
    actor.collection['primary_exception']=result.exception_info.model_dump(mode='json') if result.exception_info else None
    actor.collection['primary_final_tokens']=actor.returned_budget.used
    context=result.agent_result
    actor.collection['primary_all_rpc_usage']={k:getattr(context,k,None) for k in ('n_input_tokens','n_output_tokens','n_cache_tokens','cost_usd')} if context else None
    if actor._secondary_actor is not None:
        actor.collection['aggregate_returned_tokens']=actor.returned_budget.used+actor._secondary_actor.returned_budget.used-actor.collection['prefix_used_tokens']
    actor.collection['task_split']='benchmark_mechanism_validation_not_training';actor.collection['fit_allowed']=False
    actor.collection['capture_stop_status']=actor.collection['status']
    actor.collection['status']='completed_with_pair' if actor.collection.get('secondary_actor_done') else 'completed_without_pair'
    actor._collection_save()
    print('PAIR_PIPELINE_END',json.dumps(actor.collection),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--api-base',required=True)
    parser.add_argument('--name',default='distribution-search-pair-mechanism-20261011')
    asyncio.run(main(parser.parse_args()))
