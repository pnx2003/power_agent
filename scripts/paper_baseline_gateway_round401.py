"""Full-author GWA/Sentinel adapters on official Skills/Claw transports."""
import asyncio
import json
from pathlib import Path
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import sentry_gateway_round400 as host
from power_agent.paper_io_round458 import conversation_key,action_schema,multimodal_context

JOB,core,transport=host.JOB,host.core,host.transport
sessions,locks,spent,ordinals={},{},{},{}
captures={}
replication_progress=None
if JOB.get('replication_of_our_method'):
    from power_agent.clawarena_progress_round371 import ClawProgress
    if JOB['benchmark']=='skillsbench':
        from power_agent.skillsbench_feedback_signal_round310 import tool_error
        replication_progress=ClawProgress(JOB['progress_profile'],error_detector=tool_error)
    else:
        replication_progress=ClawProgress(JOB['progress_profile'])
_physical=core.physical


async def metered_physical(client,path,payload,audit):
    from power_agent.native_request_slots_round348 import native_request_slot
    async with native_request_slot(transport.backend_context.get(),JOB['id']+':'+audit['reply_id'],
                                   audit.get('request_ordinal',0)):
        return await _physical(client,path,payload,audit)


core.physical=metered_physical


def response(content=None,calls=None,usage=None):
    return dict(id='chatcmpl-'+uuid.uuid4().hex,object='chat.completion',created=int(time.time()),model=core.MODEL,
        choices=[dict(index=0,message=dict(role='assistant',content=content,tool_calls=calls,
                     reasoning_content=''),finish_reason='tool_calls' if calls else 'stop')],
        usage=usage or dict(prompt_tokens=0,completion_tokens=0,total_tokens=0))


async def manager(client,body,arm,audit):
    objective=next(m.get('content','') for m in body['messages'] if m.get('role')=='user')
    key=conversation_key(JOB,body,audit)
    async with locks.setdefault(key,asyncio.Lock()):
        spent.setdefault(key,0);ordinals.setdefault(key,0)
        usage=dict(prompt_tokens=0,completion_tokens=0,total_tokens=0)
        if JOB.get('calibration_collect'):
            from power_agent.public_trace_round401 import PublicTrace
            if key not in captures:
                captures[key]=PublicTrace(objective,core.DEST/'public_calibration_traces'/
                    (str(audit.get('scenario'))+'.json'))
            captures[key].observe(body['messages'])

        def emit(event):core.emit('paper_baseline_round401.jsonl',dict(audit,**event))

        if replication_progress is not None:
            ordinals[key]+=1
            return await host.original_manager(client,body,arm,dict(audit,
                progress_plan=replication_progress.plan(body['messages']),
                native_seed=(JOB['seed']*1000003+ordinals[key])%2147483647,
                sampling_policy=JOB['policy'],replicate_seed=JOB['seed']))

        async def call(payload,component):
            from power_agent.native_request_slots_round348 import native_request_slot
            remaining=JOB['total_output_budget']-spent[key]
            if remaining<=0:raise RuntimeError('Paper baseline shared output budget exhausted')
            ordinals[key]+=1
            payload=dict(payload,model=core.MODEL,max_tokens=min(payload['max_tokens'],remaining),
                seed=(JOB['seed']*1000003+ordinals[key])%2147483647)
            async with native_request_slot(transport.backend_context.get(),JOB['id']+':'+audit['reply_id'],ordinals[key]):
                data=await host.original_physical(client,'/v1/chat/completions',payload,dict(audit,phase=component))
            for field in usage:usage[field]+=data.get('usage',{}).get(field,0)
            spent[key]+=data['usage']['completion_tokens']
            return data

        if JOB['policy']=='gwa_author':
            if key not in sessions:
                from power_agent.gwa_author_round401 import GWA
                schema=action_schema(body.get('tools',[]))
                sessions[key]=GWA(directory=Path(JOB.get('gwa_session_root', core.DEST/'gwa'))/str(len(sessions)),model=core.MODEL,
                    embedding_url=JOB['embedding_url'],call=call,emit=emit,action_schema=schema)
                await asyncio.to_thread(sessions[key].engine.workspace.ltm.embed,['embedding preflight'])
            agent=sessions[key];agent.call=call
            public_messages,agent.image_data=multimodal_context(body['messages'])
            text=await agent.respond(json.dumps(dict(messages=public_messages,available_tools=body.get('tools',[]),
                output_instruction='Return a JSON object with tool_calls [{name,arguments}], and optional content. '
                                   'Use an empty tool_calls list for a final answer.'),ensure_ascii=False))
            if text.strip().startswith('```'):text='\n'.join(text.strip().splitlines()[1:-1])
            try:
                value=json.loads(text)
                if not isinstance(value.get('tool_calls'),list):
                    raise ValueError('missing tool_calls array')
            except (ValueError,AttributeError) as error:
                # Invalid model output is an agent result, not an HTTP outage
                # that earns three free provider-level resamples.
                emit(dict(component='invalid_action_format',error=str(error),raw_response=text))
                return response(text,usage=usage)
            calls=[dict(id='call_'+uuid.uuid4().hex[:20],type='function',function=dict(name=c['name'],
                arguments=json.dumps(c['arguments'],ensure_ascii=False))) for c in value['tool_calls']]
            from power_agent.sentry_chat_round400 import validate_tool_calls
            result=response(value.get('content'),calls or None,usage)
            error=validate_tool_calls(result['choices'][0]['message'],body.get('tools',[]))
            if error:emit(dict(component='invalid_tool_schema',error=error))
            return result

        messages=body['messages']
        controller=None
        if JOB['policy']=='sentinel_author':
            if key not in sessions:
                from power_agent.sentinel_author_round401 import Sentinel
                sessions[key]=Sentinel(JOB['calibration_path'],str(objective),emit,
                    episode_per_question=JOB['benchmark']=='clawarena')
            controller=sessions[key]
            messages=await asyncio.to_thread(controller.prepare,messages)
            if controller.halted:
                emit(dict(component='author_recovery_budget_exhausted'))
                return response('The recovery resource budget is exhausted; ending this attempt.')
            if controller.pending_reissue:
                calls=[dict(id='call_'+uuid.uuid4().hex[:20],type='function',function=dict(name=n,
                    arguments=json.dumps(a,ensure_ascii=False))) for n,a in controller.pending_reissue]
                controller.pending_reissue=[]
                emit(dict(component='live_evidence_regather',tool_calls=calls))
                controller.after_regather()
                return response(calls=calls)
        ordinals[key]+=1
        cap=JOB['total_output_budget']-spent[key]
        if cap<=0:raise RuntimeError('Paper baseline shared output budget exhausted')
        actor_body=dict(body,messages=messages,max_tokens=min(cap,body.get('max_tokens',65536)),
            max_completion_tokens=min(cap,body.get('max_completion_tokens',65536)))
        result=await host.original_manager(client,actor_body,arm,dict(audit,random_draw=0.,
            native_seed=(JOB['seed']*1000003+ordinals[key])%2147483647,
            sampling_policy='fixed_base',sampling_policy_overrides=dict(fixed_temperature=JOB.get('actor_temperature',.7),
                fixed_presence=0.,fixed_top_p=1.,fixed_top_k=-1)))
        spent[key]+=result['usage']['completion_tokens']
        if controller:controller.after_actor(result['usage']['completion_tokens'])
        if key in captures:captures[key].replied(result)
        return result


if JOB['policy']!='sentry_author':core.manager=manager

if __name__=='__main__':
    import uvicorn
    uvicorn.run(host.gateway.app,host='0.0.0.0' if JOB['benchmark']=='skillsbench' else '127.0.0.1',
                port=int(__import__('os').environ['RESEARCH_GATEWAY_PORT']),log_level='warning')
