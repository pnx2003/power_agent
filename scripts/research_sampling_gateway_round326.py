"""Attach registered sampling controls to the corrected official adapters."""
import collections
import importlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from power_agent.research_sampling_round326 import POLICIES

JOB = json.loads(Path(os.environ['RESEARCH_JOB_FILE']).read_text())
progress_adapter=None
if JOB.get('progress_profile') is not None:
    from power_agent.clawarena_progress_round371 import ClawProgress
    if JOB['benchmark']=='skillsbench':
        from power_agent.skillsbench_feedback_signal_round310 import tool_error
        progress_adapter=ClawProgress(JOB['progress_profile'],error_detector=tool_error)
    else:
        progress_adapter=ClawProgress(JOB['progress_profile'])
elif JOB.get('phase_profile') is not None:
    from power_agent.phase_profile_round367 import phase_plan
    phase_plan(JOB['phase_profile'],True,1)
else:POLICIES[JOB['policy']]
module = ('scripts.clawarena_paired_proxy_round314' if JOB['benchmark']=='clawarena'
          else 'scripts.skillsbench_official_gateway_round310')
gateway = importlib.import_module(module)
transport = gateway.transport if JOB['benchmark']=='clawarena' else gateway
core = transport.core
original_manager = core.manager
original_physical = core.physical
ordinals = collections.Counter()
names = {name:i+1 for i, name in enumerate(JOB['tasks'])}
for journal in (core.DEST/'physical_calls.jsonl',core.DEST/'research_replies.jsonl'):
    if journal.exists():
        for line in journal.open():
            if not line.endswith('\n'):break
            record=json.loads(line)
            key=(record.get('scenario'),record['role'])
            ordinals[key]=max(ordinals[key],record.get('request_ordinal',0))


def decorate(audit):
    if JOB.get('fixed_scenario') is not None:
        audit=dict(audit,scenario=JOB['fixed_scenario'])
    key = (audit.get('scenario'), audit['role'])
    ordinals[key] += 1
    seed = (JOB['seed']*1000003 + names.get(key[0],0)*10007
            + (1009 if key[1]=='pool' else 0) + ordinals[key]) % 2147483647
    result=dict(audit, sampling_policy=JOB['policy'], replicate_seed=JOB['seed'],
                sampling_policy_overrides=JOB.get('policy_overrides', {}),
                request_ordinal=ordinals[key], native_seed=seed,
                random_draw=random.Random(seed+719).random())
    if JOB.get('phase_profile') is not None:result['phase_profile']=JOB['phase_profile']
    return result


async def manager(client, body, arm, audit):
    audit = decorate(audit)
    if progress_adapter is not None:
        audit['progress_plan']=progress_adapter.plan(body['messages'])
    last = max((i for i,m in enumerate(body['messages']) if m.get('role')=='assistant'), default=-1)
    feedback = [dict(tool_call_id=m.get('tool_call_id'),
                     public_error=bool(core.tool_error([m])))
                for m in body['messages'][last+1:] if m.get('role')=='tool']
    started = time.monotonic()
    result = await original_manager(client, body, arm, audit)
    message = result['choices'][0]['message']
    core.emit('research_replies.jsonl', dict(audit, seconds=time.monotonic()-started,
        observed_tool_results=feedback, logical_usage=result['usage'],
        tool_calls=message.get('tool_calls') or [], finish_reason=result['choices'][0]['finish_reason']))
    return result


async def physical(client, path, payload, audit):
    if path=='/v1/chat/completions':
        # Worker policy remains fixed; seeds apply to both roles in every arm.
        audit = decorate(audit)
        payload = dict(payload, seed=audit['native_seed'])
    if JOB.get('shared_physical_slots'):
        from power_agent.native_request_slots_round348 import native_request_slot
        async with native_request_slot(transport.backend_context.get(),
                JOB['id']+':'+audit['reply_id'],audit.get('request_ordinal',0)):
            return await original_physical(client,path,payload,audit)
    return await original_physical(client, path, payload, audit)


core.manager = manager
core.physical = physical

if __name__=='__main__':
    import uvicorn
    uvicorn.run(gateway.app, host='0.0.0.0' if JOB['benchmark']=='skillsbench' else '127.0.0.1',
                port=int(os.environ['RESEARCH_GATEWAY_PORT']), log_level='warning')
