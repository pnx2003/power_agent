"""One actual tiny ordinary-chat wire canary, only with explicit --launch."""
import argparse
import asyncio
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
SOURCE=ROOT/'artifacts/online_pair_judge_Q35_source_round35_20261012'
sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
from power_agent.online_pair_judge_late_preaction_round33 import OnlinePairJudgeLatePreAction
from scripts.shared_endpoint_actor_reservations import acquire,release
from scripts.online_pair_judge_support_round33 import native_proof,validate_public_inputs
from dotenv import load_dotenv

async def run(args):
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(key,None)
    manifest=json.loads((SOURCE/'driver-manifest.json').read_text());item=manifest['trials'][0]
    config,task,public=validate_public_inputs(manifest,item)
    proof=native_proof(manifest,config,launch=args.launch)
    target=Path(manifest['required_tiny_wire_canary'])
    if not args.launch:
        print(json.dumps(dict(phase='prepared_wire_not_called',source=str(SOURCE),endpoint=item['endpoint'],
            max_tokens=256,temperature=0.,enable_thinking=False,shared_slots=1,
            native_proof_ready=proof['ready'],actual_model_API_VM_calls=0,output=str(target))));return
    if target.exists():raise RuntimeError('Preserve the once actual wire attempt; no automatic replay')
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(key,None)
    claim=None
    while claim is None:
        claim=acquire(item['endpoint'],1,'online-pair-judge-Q35-tiny-wire-round35-20261012','ordinary-chat-wire-canary')
        if claim is None:await asyncio.sleep(180)
    actor=None
    record=dict(at=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),phase='actual_single_wire_started',
        passed=False,source_snapshot=str(SOURCE),endpoint=item['endpoint'],shared_claim=claim,
        VM_calls=0,actor_trial_calls=0,model_API_requests=1,no_hidden_verifier=True)
    target.write_text(json.dumps(record,indent=2)+'\n')
    try:
        actor=OnlinePairJudgeLatePreAction(logs_dir=target.parent/'tiny_wire_agent',
            model_name=config['agent']['model_name'],**config['agent']['kwargs'])
        actor._sampling_deadline=time.monotonic()+90
        # Deliberately tiny synthetic public context; proves ordinary-wire/usage
        # transport only, not task success or actual three-turn execution.
        payload=dict(instruction='Create /tmp/ready.txt containing READY.',
            frozen_training_experience='Inspect the observed state and preserve exact output contracts.',
            public_history_for_renderer=[dict(assistant_raw='A public inspection command',feedback_raw='No target file exists.')for _ in range(3)],
            candidates=[dict(canonical_head=dict(reasoning_content='',content='',tool_calls=[dict(type='terminal_keystrokes',keystrokes=cmd)]))
                for cmd in ("printf READY > /tmp/ready.txt","printf WRONG > /tmp/ready.txt")])
        wire_observation={}
        async def response_model_hook(response):
            await response.aread()
            data=response.json()
            wire_observation['response_model']=data.get('model')if isinstance(data,dict)else None
        actor._llm._client.event_hooks.setdefault('response',[]).append(response_model_hook)
        record['requested_model_alias']=actor._llm.model_name.removeprefix('openai/')
        result=await actor._judge_pair(payload)
        record.update(wire_observation)
        record.update(phase='actual_single_wire_completed',passed=True,potentials=[result.primary,result.proposal],
            returned_tokens=actor.returned_budget.used,judge_records=actor._pair_judge_records,
            qualification='Strict winner parsed and completion usage reported; no reward-quality gate')
    except BaseException as error:
        record.update(phase='actual_single_wire_failed_no_retry',error_type=type(error).__name__,error=str(error),
            judge_records=actor._pair_judge_records if actor else[])
        raise
    finally:
        if actor:await actor._llm._client.aclose()
        release(claim['token'],reason='single_ordinary_chat_wire_finalized_no_VM')
        record.update(finished_at=datetime.now(timezone.utc).isoformat(),cleanup_complete=True)
        target.write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(dict(output=str(target),phase=record['phase'],passed=record['passed'],VM_calls=0)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true')
    asyncio.run(run(parser.parse_args()))
