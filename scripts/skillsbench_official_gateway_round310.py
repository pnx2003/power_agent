"""Sampling-only model interface for official BenchFlow/Claude Code."""
import asyncio
import contextvars
import copy
import json
import os
import sys
import time
from pathlib import Path
import httpx
from fastapi import FastAPI,Request
from fastapi.responses import JSONResponse,StreamingResponse
import uvicorn
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import clawarena_paired_proxy_round307 as core
from power_agent.skillsbench_feedback_signal_round310 import tool_error

DEST=Path(os.environ.get('SKILLSBENCH_RUN_DIR',str(ROOT/'artifacts/skillsbench_official_round310_20261019')))
core.DEST=DEST;core.tool_error=tool_error
image_context=contextvars.ContextVar('request_images',default=[])
generated_context=contextvars.ContextVar('request_generated_ids',default=None)
backend_context=contextvars.ContextVar('request_backend',default=core.BACKEND)
backend_turns={'base':0,'thought05':0}
assistant_history={}
snapshot=DEST/'assistant_history_snapshot.json'
if snapshot.exists():
    for group in json.loads(snapshot.read_text()):
        assistant_history[(group['arm'],group['task'])]=group['replies']
journal=DEST/'assistant_history_replies.jsonl'
if journal.exists():
    for line in journal.open():
        if not line.endswith('\n'):break
        record=json.loads(line)
        history=assistant_history.setdefault((record['arm'],record['scenario']),{})
        for call_id in record['call_ids']:
            history[call_id]=dict(content=record.get('content'),reasoning_content=record.get('reasoning_content'))
original_physical=core.physical

async def physical(client,path,payload,audit):
    if path=='/generate' and image_context.get():payload=dict(payload,image_data=image_context.get())
    data=await original_physical(client,path,payload,dict(audit,backend=backend_context.get()))
    if path=='/generate' and generated_context.get() is not None:
        generated_context.get().extend(int(row[1]) for row in data['meta_info']['output_token_logprobs'])
    return data
core.physical=physical
CAP_PER_ARM=int(os.environ.get('SKILLSBENCH_CONCURRENCY_PER_ARM','4'))
CAP_PER_BACKEND=int(os.environ.get('SKILLSBENCH_CONCURRENCY_PER_BACKEND',str(CAP_PER_ARM)))
app=FastAPI();limits={arm:asyncio.Semaphore(CAP_PER_ARM) for arm in ('base','thought05')};active={'base':0,'thought05':0};peak=dict(active)
backend_active={};backend_peak={};backend_condition=asyncio.Condition()

async def acquire_backend(arm):
    async with backend_condition:
        while True:
            backends=ready_backends()
            if not backends:
                try:await asyncio.wait_for(backend_condition.wait(),1)
                except asyncio.TimeoutError:pass
                continue
            offset=backend_turns[arm]%len(backends)
            ordered=backends[offset:]+backends[:offset]
            backend=min(ordered,key=lambda b:backend_active.get(b,0))
            if backend_active.get(backend,0)<CAP_PER_BACKEND:
                backend_active[backend]=backend_active.get(backend,0)+1
                backend_peak[backend]=max(backend_peak.get(backend,0),backend_active[backend])
                backend_turns[arm]+=1
                return backend
            await backend_condition.wait()

async def release_backend(backend):
    async with backend_condition:
        backend_active[backend]-=1
        backend_condition.notify_all()

def multimodal_messages(messages):
    messages=copy.deepcopy(messages);images=[]
    for m in messages:
        if not isinstance(m.get('content'),list):continue
        parts=[]
        for part in m['content']:
            if part.get('type')=='image_url':
                images.append(part['image_url']['url']);parts.append({'type':'image','image':part['image_url']['url']})
            elif part.get('type')=='image':
                images.append(part['image']);parts.append(part)
            elif part.get('type')=='text':parts.append(part)
            else:raise ValueError('Unsupported content part: '+str(part.get('type')))
        m['content']=parts
    return messages,images

async def chunks(data):
    base={k:data[k] for k in ('id','object','created','model')};base['object']='chat.completion.chunk'
    def chunk(delta,finish=None):return 'data: '+json.dumps(dict(**base,choices=[dict(index=0,delta=delta,finish_reason=finish)]),ensure_ascii=False)+'\n\n'
    choice=data['choices'][0];m=choice['message']
    yield chunk(dict(role='assistant',content=''))
    if m.get('reasoning_content'):yield chunk(dict(reasoning_content=m['reasoning_content']))
    if m.get('content'):yield chunk(dict(content=m['content']))
    if m.get('tool_calls'):yield chunk(dict(tool_calls=[dict(index=i,**call) for i,call in enumerate(m['tool_calls'])]))
    yield chunk({},choice['finish_reason'])
    yield 'data: '+json.dumps(dict(**base,choices=[],usage=data['usage']))+'\n\n'
    yield 'data: [DONE]\n\n'

@app.get('/health')
async def health():return dict(status='ok',harness='Official BenchFlow 0.6.3 / claude-agent-acp',model=core.MODEL,active=active,peak=peak,cap_per_arm=CAP_PER_ARM,cap_per_backend=CAP_PER_BACKEND,backend_active=backend_active,backend_peak=backend_peak,backends=ready_backends(),cached_assistant_turns=sum(len(h) for h in assistant_history.values()))

def ready_backends():
    result=[] if os.environ.get('SKILLSBENCH_REQUIRE_READY_PRIMARY')=='1' else [core.BACKEND]
    default=os.environ.get('SKILLSBENCH_READINESS_FILE',str(DEST/'host139'/'model_readiness.json'))
    explicit=[Path(filename) for filename in os.environ.get('SKILLSBENCH_READINESS_FILES',default).split(',') if filename.strip()]
    states=set(explicit)
    for directory in {DEST,*[p.parent for p in explicit]}:
        states.update(directory.glob('backend_readiness*.json'))
    for state in sorted(states):
        if state.exists():
            data=json.loads(state.read_text())
            if data.get('phase')=='ready' and time.time()-data['checked_at_epoch']<150 and data['backend'] not in result:result.append(data['backend'])
    allowlist=os.environ.get('SKILLSBENCH_BACKEND_ALLOWLIST')
    return [backend for backend in result if backend in allowlist.split(',')] if allowlist else result
@app.get('/{arm}/{task}/v1/models')
async def models(arm:str,task:str):return dict(object='list',data=[dict(id=core.MODEL,object='model')])
@app.post('/{arm}/{task}/v1/chat/completions')
async def chat(arm:str,task:str,request:Request):
    if arm not in limits:return JSONResponse(dict(error='Unknown arm'),status_code=404)
    body=await request.json();body['messages'],images=multimodal_messages(body['messages'])
    cap=int(body.get('max_completion_tokens') or body.get('max_tokens') or 65536)
    body['max_completion_tokens']=min(cap,65536)
    audit=dict(arm=arm,role='main',scenario=task,reply_id=core.uuid.uuid4().hex,requested_model=body.get('model'),image_count=len(images))
    fallback=os.environ.get('SKILLSBENCH_FALLBACK_GATEWAY')
    if fallback and not ready_backends():
        # Forward canonical chat history, including restored reasoning, through
        # the original gateway's own admission limits while new servers warm up.
        async with limits[arm]:
            active[arm]+=1;peak[arm]=max(peak[arm],active[arm])
            try:
                upstream_body=dict(body,stream=False)
                async with httpx.AsyncClient(trust_env=False,timeout=1200.) as client:
                    response=await client.post(fallback+f'/{arm}/{task}/v1/chat/completions',json=upstream_body)
                core.emit('fallback_routes.jsonl',dict(**audit,status=response.status_code,target=fallback))
                if response.status_code!=200:return JSONResponse(response.json(),status_code=response.status_code)
                data=response.json()
                if body.get('stream'):return StreamingResponse(chunks(data),media_type='text/event-stream')
                return JSONResponse(data)
            finally:active[arm]-=1
    async with limits[arm]:
        active[arm]+=1;peak[arm]=max(peak[arm],active[arm]);token=image_context.set(images);generated_token=generated_context.set([])
        backend=await acquire_backend(arm);backend_token=backend_context.set(backend)
        try:
            async with httpx.AsyncClient(trust_env=False,timeout=1200.) as client:data=await core.manager(client,body,arm,audit)
            ids=generated_context.get();reasoning_tokens=ids.index(core.THINK_END) if core.THINK_END in ids else len(ids)
            data['usage']['completion_tokens_details']=dict(reasoning_tokens=reasoning_tokens)
            if body.get('stream'):return StreamingResponse(chunks(data),media_type='text/event-stream')
            return JSONResponse(data)
        except httpx.HTTPStatusError as e:return JSONResponse(dict(error=e.response.text),status_code=e.response.status_code)
        except Exception as e:
            core.emit('gateway_errors.jsonl',dict(**audit,error=repr(e)));raise
        finally:
            image_context.reset(token);generated_context.reset(generated_token);backend_context.reset(backend_token);active[arm]-=1
            await release_backend(backend)

from power_agent.responses_compat_round310 import chat_request,response_object,stream as response_stream

@app.post('/{arm}/{task}/v1/responses')
async def responses(arm:str,task:str,request:Request):
    body=await request.json()
    if body.get('previous_response_id'):return JSONResponse(dict(error='Provide full stateless Responses input history'),status_code=400)
    history=assistant_history.setdefault((arm,task),{})
    translated=chat_request(body,assistant_history=history)
    core.emit('history_normalization.jsonl',dict(arm=arm,scenario=task,
        incoming_reasoning_items=sum(item.get('type')=='reasoning' for item in body.get('input',[]) if isinstance(item,dict)),
        restored_assistant_turns=sum(any(call['id'] in history for call in message.get('tool_calls',[])) for message in translated['messages'])))
    class ConvertedRequest:
        async def json(self):return translated
    result=await chat(arm,task,ConvertedRequest())
    if result.status_code!=200:return result
    completion=json.loads(result.body)
    message=completion['choices'][0]['message']
    for call in message.get('tool_calls') or []:
        history[call['id']]=dict(content=message.get('content'),reasoning_content=message.get('reasoning_content'))
    if message.get('tool_calls'):
        core.emit('assistant_history_replies.jsonl',dict(arm=arm,scenario=task,call_ids=[c['id'] for c in message['tool_calls']],content=message.get('content'),reasoning_content=message.get('reasoning_content')))
    response=response_object(completion,body)
    if body.get('stream'):return StreamingResponse(response_stream(response),media_type='text/event-stream')
    return JSONResponse(response)

if __name__=='__main__':uvicorn.run(app,host='0.0.0.0',port=int(os.environ.get('SKILLSBENCH_GATEWAY_PORT','18810')),log_level='warning')
