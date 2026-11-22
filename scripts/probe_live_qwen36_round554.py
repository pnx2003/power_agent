"""Verify genuine first-token delivery, exact final reasoning, tools and abort."""
import json,time
from pathlib import Path
import httpx
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen36_runtime_repair_round554_20261109';j=json.loads((D/'protocol/job.json').read_text());base='http://127.0.0.1:'+str(j['port'])
with httpx.Client(trust_env=False,timeout=180) as client:
 for _ in range(180):
  try:
   if client.get(base+'/health',timeout=2).status_code==200:break
  except httpx.HTTPError:pass
  time.sleep(.5)
 else:raise RuntimeError('Protocol gateway readiness timeout')
 body=dict(model=j['served_model'],stream=True,max_output_tokens=2048,input=[dict(role='user',content='Use the Read tool to read /workspace/check.txt now.')],tools=[dict(type='function',name='Read',description='Read a file.',parameters=dict(type='object',properties=dict(file_path=dict(type='string')),required=['file_path']))])
 events=[];t=time.monotonic();first_header=None;first_delta=None
 with client.stream('POST',base+'/thought05/__live_protocol__/v1/responses',json=body) as response:
  response.raise_for_status()
  for line in response.iter_lines():
   if not line.startswith('data: '):continue
   x=json.loads(line[6:]);events.append(x)
   if first_header is None:first_header=time.monotonic()-t
   if x['type']=='response.reasoning_summary_text.delta' and first_delta is None:first_delta=time.monotonic()-t
   if x['type']=='error':raise RuntimeError(x.get('message'))
 elapsed=time.monotonic()-t;final=events[-1]['response'];reasoning=''.join(e.get('delta','') for e in events if e['type']=='response.reasoning_summary_text.delta');official=''.join(p['text'] for item in final['output'] if item['type']=='reasoning' for p in item['summary'])
 assert reasoning==official,(reasoning,official)
 calls=[x for x in final['output'] if x['type']=='function_call'];assert calls
 for call in calls:json.loads(call['arguments'])
 assert first_delta is not None and first_delta<elapsed
 cancel_body=dict(model=j['served_model'],stream=True,max_output_tokens=65536,input=[dict(role='user',content='Derive and explain the spectral theorem for real symmetric matrices in detail, considering all intermediate steps.')])
 with client.stream('POST',base+'/thought05/__cancel_protocol__/v1/responses',json=cancel_body) as response:
  response.raise_for_status()
  for line in response.iter_lines():
   if line.startswith('data: ') and json.loads(line[6:])['type']=='response.reasoning_summary_text.delta':break
 for _ in range(50):
  time.sleep(.2);load=client.get(j['endpoint']+'/get_load',timeout=3).json()
  if sum(v.get('num_reqs',0) or 0 for v in load)==0:break
 else:raise RuntimeError('Cancelled native generation still occupies the server')
 health=client.get(base+'/health',timeout=3).json()
 assert not sum(health.get('active',{}).values())
 result=dict(at=time.time(),passed=True,first_event_seconds=first_header,first_reasoning_seconds=first_delta,complete_seconds=elapsed,reasoning_matches_final=True,tool_calls_valid=True,cancelled_native_load=0,active_gateway_requests=health.get('active'),usage=final['usage'])
 (D/'protocol/events.json').write_text(json.dumps(events,indent=2));(D/'protocol/verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
