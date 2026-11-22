"""Enable the original missing-only queue after local Qwen3.5 serves a response."""
import json,os,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/local_qwen35_switch_round544_20261107';URL='http://127.0.0.1:18620'
def write(p,d):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2));tmp.replace(p)
def main():
 for k in list(os.environ):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
 import httpx
 end=time.time()+1800;last=None
 with httpx.Client(trust_env=False,timeout=180) as c:
  while time.time()<end:
   state=json.loads((D/'model_supervisor.json').read_text())
   if state.get('exit_code') is not None:
    write(D/'validation.json',dict(at=time.time(),phase='model_start_failed',exit_code=state['exit_code']));return
   try:
    c.get(URL+'/health',timeout=3).raise_for_status()
    model=c.get(URL+'/v1/models',timeout=3).json()['data'][0]['id']
    if model!='Qwen/Qwen3.5-35B-A3B':raise RuntimeError('Model identity differs from requested Qwen3.5')
    response=c.post(URL+'/v1/chat/completions',json=dict(model=model,messages=[dict(role='user',content='Reply with exactly READY.')],temperature=0,max_tokens=64,chat_template_kwargs=dict(enable_thinking=False)))
    response.raise_for_status();body=response.json();reply=body['choices'][0]['message'].get('content') or ''
    if 'READY' not in reply:raise RuntimeError('Startup generation did not return READY')
    write(D/'validation.json',dict(at=time.time(),phase='ready',model=model,reply=reply,usage=body.get('usage'),endpoint='http://109.22.117.207:18620',qwen36_new_requests_paused=True))
    write(R/'artifacts/original_benchmarks_finish_round542_20261107/endpoint_overrides.json',dict(qwen36=[],qwen35=['http://109.22.117.207:18620']))
    return
   except Exception as e:
    last=type(e).__name__;write(D/'validation.json',dict(at=time.time(),phase='warming_up',last_error=last));time.sleep(5)
 write(D/'validation.json',dict(at=time.time(),phase='startup_timeout',last_error=last))
if __name__=='__main__':main()
