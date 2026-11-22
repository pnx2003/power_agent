"""Check real streaming and cancellation from inside the assessment VM."""
import json,os,shlex,time
from pathlib import Path
for k in list(os.environ):
 if k.lower() in ['http_proxy','https_proxy','all_proxy']:os.environ.pop(k)
os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen36_end_to_end_repair_round556_20261109'
from power_agent.agentbay_key_pool_round395 import install,PRIVATE
install()
from agentbay import AgentBay
from loguru import logger
logger.remove()
code="""import json,time,urllib.request
op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
with op.open('http://127.0.0.1:18811/health',timeout=3) as r:health=json.load(r)
assert health.get('stream_protocol')==2,health
body=dict(model='Qwen/Qwen3.6-35B-A3B',stream=True,max_output_tokens=65536,input=[dict(role='user',content='Explain in complete mathematical detail all the steps of the spectral theorem proof, then derive its applications to quadratic forms.')])
req=urllib.request.Request('http://127.0.0.1:18811/thought05/__vm_stream_probe556__/v1/responses',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
started=time.monotonic();first=None;reasoning=None
with op.open(req,timeout=20) as response:
 for line in response:
  if not line.startswith(b'data: '):continue
  x=json.loads(line[6:])
  if first is None:first=time.monotonic()-started
  if x['type']=='error':raise RuntimeError(x)
  if x['type']=='response.reasoning_summary_text.delta':reasoning=time.monotonic()-started;break
assert reasoning is not None
print(json.dumps(dict(remote_vm_verified=True,stream_protocol=2,first_event_seconds=first,first_reasoning_seconds=reasoning,consumer_closed_after_first_reasoning=True)))
"""
for attempt in range(90):
 p=D/'diagnostic/private/thought05-0.json'
 if p.exists():
  try:
   conf=json.loads(p.read_text());session=AgentBay(api_key=json.loads(PRIVATE.read_text())['keys'][0]).get(conf['session_id']).session
   gateway_log=D/'diagnostic/gateway.log'
   abort_before=gateway_log.read_text().count('/abort_request "HTTP/1.1 200 OK"') if gateway_log.exists() else 0
   result=session.command.run('unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY\npython3 -c '+shlex.quote(code),timeout_ms=25000)
   output=[json.loads(l) for l in result.output.splitlines() if l.startswith('{"remote_vm_verified"')]
   if output:
    for _ in range(30):
     log=D/'diagnostic/physical_calls.jsonl';rows=[json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
     cancelled=any(x.get('scenario')=='__vm_stream_probe556__' and x.get('error')=='ConsumerDisconnected' for x in rows) or gateway_log.read_text().count('/abort_request "HTTP/1.1 200 OK"')>abort_before
     if cancelled:break
     time.sleep(.5)
    if not cancelled:raise RuntimeError('VM disconnect not propagated to native generation')
    data=json.loads((D/'protocol/verification.json').read_text());data.update(output[-1],native_cancel_verified=True,at=time.time());(D/'protocol/verification.json').write_text(json.dumps(data,indent=2));print(json.dumps(data));break
  except Exception as error:
   (D/'protocol/vm_probe_status.json').write_text(json.dumps(dict(at=time.time(),attempt=attempt,error=type(error).__name__)))
 time.sleep(10)
else:raise RuntimeError('VM stream verification did not complete')
