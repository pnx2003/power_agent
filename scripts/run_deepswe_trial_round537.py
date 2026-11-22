"""One original DeepSWE trial; the queue owns worker VM reuse and teardown."""
import argparse, asyncio, json, os, sys, time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R))

async def run(args):
    for key in list(os.environ):
        if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
    os.environ.update(AGENTBAY_LOG_LEVEL='CRITICAL',LITELLM_LOCAL_MODEL_COST_MAP='True')
    from loguru import logger
    logger.remove()
    from power_agent.agentbay_key_pool_round395 import install,PRIVATE
    install();os.environ['AGENTBAY_API_KEY']=json.loads(PRIVATE.read_text())['keys'][0]
    from pier.models.trial.config import TrialConfig
    from pier.trial.trial import Trial
    job=json.loads(args.job.read_text());folder=Path(job['folder'])/'tasks'/args.task
    folder.mkdir(parents=True,exist_ok=True)
    cfg=TrialConfig.model_validate(dict(task={'path':str(R/'third_party/deep-swe/tasks'/args.task)},
        trial_name=args.task+'__'+job['arm']+'__'+str(args.attempt),trials_dir=str(folder/'trials'),
        agent={'import_path':'power_agent.pier_mini_swe_round537:MiniSweAgent','model_name':job['served_model'],
               'kwargs':{'api_base':f"http://127.0.0.1:{job['port']}/{job['gateway_arm']}/{args.task}/v1",'step_limit':200,'max_tokens':65536}},
        environment={'import_path':'power_agent.pier_agentbay_round537:DeepSWEEnvironment',
                     'kwargs':{'existing_session_id':args.session}}))
    trial=await Trial.create(cfg);result=await trial.run();value=json.loads(result.model_dump_json())
    record=folder/f'attempt_{args.attempt}.json';record.write_text(json.dumps(value,indent=2))
    rewards=(value.get('verifier_result') or {}).get('rewards') or {}
    valid=rewards.get('reward') in (0,1) and (value.get('exception_info') or {}).get('exception_type') in (None,'AgentTimeoutError')
    outcome=dict(at=time.time(),task=args.task,arm=job['arm'],valid=valid,score=rewards.get('reward'),
                 result=str(record),exception=(value.get('exception_info') or {}).get('exception_type'),session_id=args.session)
    (folder/f'outcome_{args.attempt}.json').write_text(json.dumps(outcome,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--task',required=True)
    p.add_argument('--session',required=True);p.add_argument('--attempt',type=int,default=1)
    asyncio.run(run(p.parse_args()))
