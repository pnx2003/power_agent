"""One genuine full-task actor with physical RPC accounting and official grading."""
import argparse
import asyncio
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
SOURCE=ROOT/'artifacts/opus_coach_actor_source_round53_20261013'
sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
from dotenv import load_dotenv
from loguru import logger
from harbor.models.trial.config import TrialConfig
from harbor.trial.trial import Trial
from power_agent.opus_action_coach_agent import OpusActionCoachAgent as DirectActionReferenceAgent
from scripts.prefix128_support_round36 import validate_public_inputs,native_proof,official_verifier_evidence
from scripts.shared_endpoint_actor_reservations import acquire,release


def stamp():return datetime.now(timezone.utc).isoformat()


async def main(args):
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']:
        os.environ.pop(key,None)
    logger.remove();logger.disable('agentbay')
    manifest=json.loads((SOURCE/'driver-manifest.json').read_text())
    item=next(r for r in manifest['trials'] if r['name']==args.name)
    configuration,task,inputs=validate_public_inputs(manifest,item)
    proof=native_proof(manifest,configuration,launch=args.launch)
    config=TrialConfig.model_validate(configuration)
    if not args.launch:
        directory=ROOT/'artifacts/opus_coach_constructor_round53_20261013'/args.name/'agent'
        directory.mkdir(parents=True,exist_ok=True)
        actor=DirectActionReferenceAgent(logs_dir=directory,model_name=configuration['agent']['model_name'],**configuration['agent']['kwargs'])
        print(json.dumps(dict(name=args.name,arm=actor.cegis_arm,MH_steps=actor._mcmc_steps,
            output_limit=actor.returned_budget.limit,native_backend=type(actor._llm).__name__,
            native_lifecycle_ready=proof['ready'],source=str(SOURCE),executed=False)))
        await actor._llm._client.aclose();return
    directory=Path(config.trials_dir)/config.trial_name
    if directory.exists():raise RuntimeError('Preserve this once-attempted trial')
    claim=None
    while claim is None:
        claim=acquire(item['endpoint'],1,args.name,'full-task-public-oracle')
        if claim is None:await asyncio.sleep(5)
    trial=None;summary=dict(name=args.name,arm=item['arm'],task=item['task'],at=stamp(),phase='admitted',
        source_snapshot=str(SOURCE),registration=manifest['registration'],claim=claim,
        public_inputs=inputs,native_parent_lifecycle_proof=proof,start=time.monotonic())
    counters=dict(requests=0,responses=0,valid_input_responses=0,valid_output_responses=0,
        known_input_tokens=0,known_output_tokens=0)
    def save():
        (directory/'direct-action-outcome.json').write_text(json.dumps(summary,indent=2,default=str)+'\n')
    def append(row):
        with (directory/'physical-rpc-usage.jsonl').open('a')as file:file.write(json.dumps(row)+'\n')
    class BilledLLM(DirectActionReferenceAgent.LLM_CLASS):
        def __init__(self,**kwargs):
            super().__init__(**kwargs)
            async def request(request):
                counters['requests']+=1
                request.extensions['probe_usage']=(counters['requests'],time.monotonic())
                append(dict(event='request_started',serial=counters['requests'],path=request.url.path,at=stamp()))
            async def response(response):
                await response.aread();serial,started=response.request.extensions['probe_usage']
                try:
                    body=response.json()
                    if isinstance(body,list)and len(body)==1:body=body[0]
                    usage=body.get('meta_info') or body.get('usage') or {}
                except (ValueError,AttributeError):usage={}
                inputs=usage.get('prompt_tokens',usage.get('input_tokens'));outputs=usage.get('completion_tokens',usage.get('output_tokens'))
                counters['responses']+=1
                for name,value in [('input',inputs),('output',outputs)]:
                    if type(value)is int and value>=0:
                        counters['valid_'+name+'_responses']+=1;counters['known_'+name+'_tokens']+=value
                append(dict(event='response_received',serial=serial,status=response.status_code,provider='opus' if response.request.url.path.endswith('/messages') else 'actor',usage=usage,
                    seconds=time.monotonic()-started,at=stamp()))
            DirectActionReferenceAgent.coach_event_hooks=dict(request=[request],response=[response])
            self._client.event_hooks.setdefault('request',[]).append(request)
            self._client.event_hooks.setdefault('response',[]).append(response)
    DirectActionReferenceAgent.LLM_CLASS=BilledLLM
    try:
        trial=await Trial.create(config)
        (directory/'registered-config.json').write_text(json.dumps(configuration,indent=2)+'\n')
        summary.update(phase='native_trial_started',trial=str(directory));save()
        print('ORACLE_TRIAL_START',args.name,flush=True)
        try:
            await trial.run()
        finally:
            result=trial.result;actor=trial.agent
            evidence=official_verifier_evidence(directory)
            raw=(result.verifier_result.rewards.get('reward') if result.verifier_result else None)
            all_usage=counters['requests']==counters['responses']==counters['valid_input_responses']==counters['valid_output_responses']
            log=directory/'trial.log'
            cleanup=log.is_file()and '[agentbay] session deleted' in log.read_text(errors='replace')
            summary.update(phase='native_trial_finalized',raw_reward=raw,
                effective_official_reward=raw if evidence['valid'] else None,
                original_exception=result.exception_info.model_dump(mode='json')if result.exception_info else None,
                official_execution=evidence,cleanup_complete=cleanup,
                returned_output_tokens=actor.returned_budget.used,total_output_limit=actor.returned_budget.limit,
                physical_RPC=dict(counters,usage_complete=all_usage),
                physical_output_matches_charge=all_usage and counters['known_output_tokens']==actor.returned_budget.used,
                public_oracle=dict(arm=actor.cegis_arm,records=actor.oracle_records,attempts=actor._oracle_attempts,distinct_versions=len(actor._oracle_versions),feedback_tokens=actor._oracle_feedback_tokens),
                opus_coach=dict(arm=actor.coach_arm,records=actor.coach_records,consumed=actor._coach_consumed,teacher_model='claude-opus-5-5',provider_USD=None),
                direct_action_mode=actor.direct_action_mode,reference_observation=dict(consumed=actor._reference_consumed,records=actor.reference_records),final_source_audit=actor.final_source_audit,
                generation_ledger=actor._decode_ledger.summary(),
                full_agent_metadata=result.agent_result.model_dump(mode='json')if result.agent_result else None,
                elapsed_seconds=time.monotonic()-summary['start'],finished_at=stamp(),
                provider_VM_USD=None,Fable_calls=0,hidden_verifier_used_online=False)
            save()
        print('ORACLE_TRIAL_END',json.dumps(dict(name=args.name,reward=summary['effective_official_reward'],cleanup=summary['cleanup_complete'])),flush=True)
    finally:
        if trial is None or summary.get('cleanup_complete'):
            release(claim['token'],'full_task_trial_terminal_and_cleaned')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--name',required=True);parser.add_argument('--launch',action='store_true')
    asyncio.run(main(parser.parse_args()))
