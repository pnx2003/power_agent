"""Three-server ClawArena gateway; adaptive manager and fixed worker pool."""
import json
import os
from pathlib import Path
import sys

import httpx
from fastapi import FastAPI,Request
from fastapi.responses import JSONResponse,StreamingResponse
import uvicorn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
DEST=Path(os.environ['CLAW_PAIRED_DEST'])
os.environ['SKILLSBENCH_RUN_DIR']=str(DEST)
os.environ['SKILLSBENCH_CONCURRENCY_PER_ARM']=os.environ.get('CLAW_CONCURRENCY_PER_ARM','24')
os.environ['SKILLSBENCH_CONCURRENCY_PER_BACKEND']='8'
from scripts import skillsbench_official_gateway_round310 as transport
from power_agent.clawarena_feedback_signal_round309 import tool_error
from power_agent.clawarena_history_round324 import ReasoningHistory
FEEDBACK_REVISION=os.environ.get('CLAW_FEEDBACK_REVISION','round309')
if FEEDBACK_REVISION=='round328':
    from power_agent.clawarena_feedback_round328 import tool_error
transport.core.tool_error=tool_error
history=ReasoningHistory(DEST/'clawarena_reasoning_history.jsonl')
from power_agent.clawarena_scenario_round466 import scenario_ids, identify_scenario
_job_path=os.environ.get('RESEARCH_JOB_FILE')
SCENARIOS=scenario_ids(json.loads((DEST/'inventory.json').read_text()),
    json.loads(Path(_job_path).read_text()) if _job_path else None)
app=FastAPI()

@app.get('/health')
async def health():
    result=await transport.health()
    result['harness']='Official ClawArena-Team; adaptive manager / fixed worker pool'
    result['adapter_revision']='clawarena-round324'
    result['reasoning_history_entries']=len(history.replies)
    result['method_scope']='manager_only'
    result['feedback_revision']=FEEDBACK_REVISION
    return result

@app.get('/{arm}/{role}/v1/models')
async def models(arm:str,role:str):return await transport.models(arm,role)

@app.post('/{arm}/{role}/v1/chat/completions')
async def chat(arm:str,role:str,request:Request):
    if arm not in transport.limits or role not in ('main','pool'):
        return JSONResponse(dict(error='Unknown arm or role'),status_code=404)
    body=await request.json()
    body['messages'],restored=history.restore(body['messages'],arm,role)
    scenario=identify_scenario(body['messages'],SCENARIOS)
    body['max_completion_tokens']=min(int(body.get('max_completion_tokens') or body.get('max_tokens') or 24000),24000)
    audit=dict(arm=arm,role=role,scenario=scenario,reply_id=transport.core.uuid.uuid4().hex,
               feedback_revision=FEEDBACK_REVISION)
    transport.core.emit('clawarena_history_normalization.jsonl',dict(audit,
        adapter_revision='clawarena-round324',restored_assistant_turns=restored))
    async with transport.limits[arm]:
        transport.active[arm]+=1;transport.peak[arm]=max(transport.peak[arm],transport.active[arm])
        backend=await transport.acquire_backend(arm)
        token=transport.backend_context.set(backend)
        try:
            async with httpx.AsyncClient(trust_env=False,timeout=1200) as client:
                if role=='main':
                    body['messages'],images=transport.multimodal_messages(body['messages'])
                    image_token=transport.image_context.set(images)
                    generated_token=transport.generated_context.set([])
                    try:
                        data=await transport.core.manager(client,body,arm,audit)
                        ids=transport.generated_context.get()
                        reasoning_tokens=ids.index(transport.core.THINK_END) if transport.core.THINK_END in ids else len(ids)
                        data['usage']['completion_tokens_details']=dict(reasoning_tokens=reasoning_tokens)
                    finally:
                        transport.image_context.reset(image_token)
                        transport.generated_context.reset(generated_token)
                else:
                    stream=body.pop('stream',False)
                    body.update(temperature=.6,top_p=.95,top_k=20,presence_penalty=0.)
                    data=await transport.core.physical(client,'/v1/chat/completions',body,dict(audit,phase='fixed_worker'))
                    body['stream']=stream
            history.remember(arm,role,data['choices'][0]['message'])
            if body.get('stream'):return StreamingResponse(transport.chunks(data),media_type='text/event-stream')
            return JSONResponse(data)
        except httpx.HTTPStatusError as exc:
            return JSONResponse(dict(error=exc.response.text),status_code=exc.response.status_code)
        except Exception as exc:
            transport.core.emit('gateway_errors.jsonl',dict(audit,error=repr(exc)))
            raise
        finally:
            transport.backend_context.reset(token)
            transport.active[arm]-=1
            await transport.release_backend(backend)

if __name__=='__main__':uvicorn.run(app,host='127.0.0.1',port=int(os.environ.get('CLAW_GATEWAY_PORT','18724')),log_level='warning')
