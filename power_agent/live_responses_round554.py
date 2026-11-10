"""Stream genuine native reasoning and cancel inference when the consumer leaves."""
import asyncio,contextvars,copy,json,time,uuid
import httpx
from fastapi.responses import JSONResponse,StreamingResponse
from power_agent.responses_compat_round310 import chat_request,response_object,stream as final_stream
PROGRESS=contextvars.ContextVar('native_progress554',default=None)

async def physical(original,emit,client,path,payload,audit,default_backend):
 callback=PROGRESS.get()
 if path!='/generate' or callback is None:return await original(client,path,payload,audit)
 backend=audit.get('backend',default_backend);rid='live554_'+uuid.uuid4().hex;started=time.monotonic();data=None;status=None
 body=dict(payload,stream=True,rid=rid,sampling_params=dict(payload['sampling_params'],stream_interval=32))
 try:
  async with client.stream('POST',backend+path,json=body) as response:
   status=response.status_code;response.raise_for_status()
   async for line in response.aiter_lines():
    if not line.startswith('data:'):continue
    content=line[5:].strip()
    if content=='[DONE]':break
    data=json.loads(content)
    if data.get('error'):raise RuntimeError(str(data['error']))
    callback(data.get('text',''),bool(data.get('meta_info',{}).get('finish_reason')))
  if data is None:raise RuntimeError('Native stream returned no generation')
  meta=data.get('meta_info',{});usage=dict(prompt_tokens=meta.get('prompt_tokens',0),completion_tokens=meta.get('completion_tokens',0),prompt_tokens_details=dict(cached_tokens=meta.get('cached_tokens',0)))
  emit('physical_calls.jsonl',dict(audit,endpoint=backend+path,status=status,usage=usage,seconds=time.monotonic()-started,error=None,native_stream=True,rid=rid))
  return data
 except asyncio.CancelledError:
  emit('physical_calls.jsonl',dict(audit,endpoint=backend+path,status=status,seconds=time.monotonic()-started,error='ConsumerDisconnected',native_stream=True,rid=rid))
  async def abort():
   try:
    async with httpx.AsyncClient(trust_env=False,timeout=3) as abort_client:await abort_client.post(backend+'/abort_request',json=dict(rid=rid))
   except httpx.HTTPError:pass
  await asyncio.shield(abort())
  raise
 except Exception as error:
  emit('physical_calls.jsonl',dict(audit,endpoint=backend+path,status=status,seconds=time.monotonic()-started,error=repr(error),native_stream=True,rid=rid));raise

async def responses(gateway,arm,task,request):
 body=await request.json()
 if body.get('previous_response_id'):return JSONResponse(dict(error='Provide full stateless Responses input history'),status_code=400)
 history=gateway.assistant_history.setdefault((arm,task),{});translated=chat_request(body,assistant_history=history);translated['stream']=False
 gateway.core.emit('history_normalization.jsonl',dict(arm=arm,scenario=task,incoming_reasoning_items=sum(x.get('type')=='reasoning' for x in body.get('input',[]) if isinstance(x,dict)),restored_assistant_turns=sum(any(c['id'] in history for c in m.get('tool_calls',[])) for m in translated['messages']),live_stream=bool(body.get('stream'))))
 class Converted:
  async def json(self):return translated
 async def evaluate():
  result=await gateway.chat(arm,task,Converted())
  if result.status_code!=200:raise RuntimeError('Gateway returned '+str(result.status_code)+': '+result.body.decode()[:300])
  completion=json.loads(result.body);message=completion['choices'][0]['message']
  for call in message.get('tool_calls') or []:history[call['id']]=dict(content=message.get('content'),reasoning_content=message.get('reasoning_content'))
  if message.get('tool_calls'):gateway.core.emit('assistant_history_replies.jsonl',dict(arm=arm,scenario=task,call_ids=[c['id'] for c in message['tool_calls']],content=message.get('content'),reasoning_content=message.get('reasoning_content')))
  return response_object(completion,body)
 if not body.get('stream'):
  async def nonstream():
   token=PROGRESS.set(lambda text,finished:None)
   try:return await evaluate()
   finally:PROGRESS.reset(token)
  producer=asyncio.create_task(nonstream())
  try:
   while not producer.done():
    await asyncio.wait({producer},timeout=.25)
    if hasattr(request,'is_disconnected') and await request.is_disconnected():
     producer.cancel();await asyncio.gather(producer,return_exceptions=True)
     return JSONResponse(dict(error='Consumer disconnected'),status_code=499)
   return JSONResponse(await producer)
  finally:
   if not producer.done():producer.cancel()
   await asyncio.gather(producer,return_exceptions=True)
 async def events():
  sequence=0;response_id='resp_'+uuid.uuid4().hex;reasoning_id='rs_'+uuid.uuid4().hex;queue=asyncio.Queue();reasoning_added=False;emitted=0;closed=False
  def event(kind,**data):
   nonlocal sequence
   item=dict(type=kind,sequence_number=sequence,**data);sequence+=1
   return 'event: '+kind+'\ndata: '+json.dumps(item,ensure_ascii=False)+'\n\n'
  def progress(text,finished):
   nonlocal emitted,closed
   if closed:return
   prefix,delimiter,_=text.partition('</think>');safe=prefix if delimiter or finished else prefix[:-7] if len(prefix)>7 else ''
   if safe and len(safe)>emitted:queue.put_nowait(('delta',safe[emitted:]));emitted=len(safe)
   if delimiter:closed=True
  async def produce():
   token=PROGRESS.set(progress)
   try:queue.put_nowait(('done',await evaluate()))
   except asyncio.CancelledError:raise
   except Exception as error:queue.put_nowait(('error',repr(error)))
   finally:PROGRESS.reset(token)
  producer=asyncio.create_task(produce())
  initial=dict(id=response_id,object='response',created_at=int(time.time()),status='in_progress',model=body.get('model'),output=[],usage=None,error=None)
  try:
   yield event('response.created',response=initial);yield event('response.in_progress',response=initial)
   while True:
    try:kind,value=await asyncio.wait_for(queue.get(),10)
    except asyncio.TimeoutError:
     yield ': keep-alive\n\n';continue
    if kind=='delta':
     if not reasoning_added:
      reasoning_added=True
      yield event('response.output_item.added',output_index=0,item=dict(id=reasoning_id,type='reasoning',summary=[]))
      yield event('response.reasoning_summary_part.added',item_id=reasoning_id,output_index=0,summary_index=0,part=dict(type='summary_text',text=''))
     yield event('response.reasoning_summary_text.delta',item_id=reasoning_id,output_index=0,summary_index=0,delta=value)
    elif kind=='error':
     yield event('error',code='gateway_generation_failed',message=value);break
    else:
     value['id']=response_id
     for item in value['output']:
      if item['type']=='reasoning' and reasoning_added:item['id']=reasoning_id
     async for serialized in final_stream(value):
      data=json.loads(next(line[6:] for line in serialized.splitlines() if line.startswith('data: ')));name=data.pop('type');data.pop('sequence_number',None)
      if name in ['response.created','response.in_progress']:continue
      if reasoning_added and name in ['response.reasoning_summary_text.delta','response.reasoning_summary_part.added']:continue
      if reasoning_added and name=='response.output_item.added' and data.get('item',{}).get('type')=='reasoning':continue
      yield event(name,**data)
     break
  finally:
   if not producer.done():producer.cancel()
   await asyncio.gather(producer,return_exceptions=True)
 return StreamingResponse(events(),media_type='text/event-stream',headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})
