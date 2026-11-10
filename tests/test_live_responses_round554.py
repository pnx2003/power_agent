import asyncio,json,types
from fastapi.responses import JSONResponse
from power_agent.live_responses_round554 import PROGRESS,responses

class Request:
 async def json(self):return dict(model='Qwen/Qwen3.6-35B-A3B',stream=True,input='test',max_output_tokens=100)

def gateway(cancelled,finished):
 async def chat(arm,task,request):
  try:
   callback=PROGRESS.get();callback('Actual reasoning from the model',False);await asyncio.sleep(.02)
   callback('Actual reasoning from the model.</think>',True);await asyncio.sleep(.02);finished.append(True)
   return JSONResponse(dict(id='chat',model='Qwen/Qwen3.6-35B-A3B',choices=[dict(message=dict(reasoning_content='Actual reasoning from the model.',content='',tool_calls=[dict(id='c',function=dict(name='Read',arguments='{"file_path":"/tmp/a"}'))]),finish_reason='tool_calls')],usage=dict(prompt_tokens=10,completion_tokens=20,total_tokens=30)))
  except asyncio.CancelledError:cancelled.append(True);raise
 return types.SimpleNamespace(assistant_history={},core=types.SimpleNamespace(emit=lambda *a:None),chat=chat)

def parse(chunk):
 return json.loads(next(l[6:] for l in chunk.splitlines() if l.startswith('data: ')))

def test_real_deltas_arrive_before_completion_without_duplicating_reasoning():
 async def run():
  cancelled=[];finished=[];g=gateway(cancelled,finished);response=await responses(g,'thought05','task',Request());events=[]
  async for chunk in response.body_iterator:
   e=parse(chunk)
   if e['type']=='response.created':assert not finished
   if e['type']=='response.reasoning_summary_text.delta':assert not finished
   events.append(e)
  final=events[-1]['response'];text=''.join(e.get('delta','') for e in events if e['type']=='response.reasoning_summary_text.delta')
  assert text==final['output'][0]['summary'][0]['text']=='Actual reasoning from the model.'
  assert final['output'][1]['type']=='function_call' and 'c' in g.assistant_history['thought05','task']
  assert [e['sequence_number'] for e in events]==list(range(len(events)))
  assert not cancelled
 asyncio.run(run())

def test_consumer_close_cancels_generation():
 async def run():
  cancelled=[];finished=[];response=await responses(gateway(cancelled,finished),'thought05','task',Request());iterator=response.body_iterator
  while True:
   e=parse(await anext(iterator))
   if e['type']=='response.reasoning_summary_text.delta':break
  await iterator.aclose();assert cancelled and not finished
 asyncio.run(run())
