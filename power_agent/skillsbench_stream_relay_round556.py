"""Preserve SSE timing and propagate remote consumer cancellation."""
import asyncio

class ConsumerDisconnected(Exception):pass

async def forward(relay,model,remote,headers,job,gateway):
 async def generate():
  if job['body'].get('stream'):
   async with model.stream('POST',gateway+job['path'],json=job['body']) as response:
    async def send(packet):
     r=await relay.post(remote+'/rpc/chunk/'+job['id'],json=packet,headers=headers)
     if r.status_code==404:raise ConsumerDisconnected()
     r.raise_for_status()
    await send(dict(status=response.status_code,content_type=response.headers.get('content-type','text/event-stream')))
    async for text in response.aiter_text():
     if text:await send(dict(text=text))
    await send(dict(done=True))
  else:
   response=await model.post(gateway+job['path'],json=job['body'])
   result=dict(status=response.status_code,body=response.text,content_type=response.headers.get('content-type','application/json'))
   done=await relay.post(remote+'/rpc/complete/'+job['id'],json=result,headers=headers);done.raise_for_status()
 async def watch():
  while True:
   await asyncio.sleep(1)
   response=await relay.get(remote+'/rpc/state/'+job['id'],headers=headers)
   if response.status_code==404:return
   response.raise_for_status()
 producer=asyncio.create_task(generate());consumer=asyncio.create_task(watch())
 try:
  await asyncio.wait([producer,consumer],return_when=asyncio.FIRST_COMPLETED)
  if producer.done():
   try:await producer
   except ConsumerDisconnected:pass
  else:await consumer
 finally:
  for task in [producer,consumer]:
   if not task.done():task.cancel()
  await asyncio.gather(producer,consumer,return_exceptions=True)
