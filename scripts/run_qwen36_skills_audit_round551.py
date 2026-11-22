"""Verify the repaired decoder through its real gateway, then complete full81."""
import json,os,socket,subprocess,time,urllib.request
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen36_skills_audit_round551_20261108'
PY=R/'artifacts/clawarena_team_env_round305/bin/python';GP=R/'.venvs/paper_baselines_round401/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.tmp551');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def main():
 for k in list(os.environ):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
 import httpx
 from scripts import run_research_supplement_round326 as helper
 j=read(D/'fcd_full81/job.json');deadline=time.time()+1800
 while time.time()<deadline:
  try:
   response=httpx.get(j['endpoint']+'/v1/models',timeout=3,trust_env=False);response.raise_for_status()
   assert response.json()['data'][0]['id']==j['served_model'];break
  except Exception:
   write(D/'status.json',dict(at=time.time(),phase='waiting_for_qwen36',planned=81));time.sleep(5)
 else:raise RuntimeError('Qwen3.6 did not become ready within30 minutes')
 if not read(D/'preflight/verification.json').get('passed'):
  pre=D/'preflight';pre.mkdir(exist_ok=True);spec=dict(j,folder=str(pre))
  with socket.socket() as sock:sock.bind(('127.0.0.1',0));spec['port']=sock.getsockname()[1]
  write(pre/'job.json',spec);helper.PORT=spec['port'];env=helper.environment(pre)
  env.update(SKILLSBENCH_SERVED_MODEL=j['served_model'],QWEN36_PRIMARY_BACKEND=j['endpoint'],QWEN36_BACKENDS=j['endpoint'],PYTHONPATH=str(R),AGENTBAY_LOG_LEVEL='CRITICAL',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
  write(D/'status.json',dict(at=time.time(),phase='gateway_protocol_preflight',planned=81))
  with (pre/'gateway.log').open('ab') as log:
   child=subprocess.Popen([str(GP),j['gateway_script']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
  try:
   url='http://127.0.0.1:'+str(spec['port'])
   with httpx.Client(trust_env=False,timeout=240) as client:
    for _ in range(120):
     if child.poll() is not None:raise RuntimeError('Audit gateway failed to start')
     try:
      h=client.get(url+'/health',timeout=2)
      if h.status_code==200:assert h.json()['model']==j['served_model'];break
     except httpx.HTTPError:pass
     time.sleep(.5)
    else:raise RuntimeError('Audit gateway readiness timeout')
    body=dict(model=j['served_model'],max_output_tokens=4096,tools=[dict(type='function',name='Read',description='Read a file.',parameters=dict(type='object',properties=dict(file_path=dict(type='string')),required=['file_path']))],input=[dict(role='user',content='Call Read to read /workspace/check.txt now. If Read fails, read /workspace/backup.txt instead. Use one tool call per reply.')])
    replies=[]
    for turn in range(3):
     reply=client.post(url+'/thought05/__protocol__/v1/responses',json=body);reply.raise_for_status();data=reply.json();replies.append(data)
     calls=[q for q in data['output'] if q['type']=='function_call']
     if turn<2 and not calls:raise RuntimeError('Real gateway preflight failed tool round trip')
     if not calls:break
     for call in calls:json.loads(call['arguments'])
     body['input'].extend(calls);flattened=[]
     for item in data['output']:
      if item['type']=='reasoning':flattened.extend(p['text'] for p in item['summary'])
      elif item['type']=='message':flattened.extend(p['text'] for p in item['content'])
     body['input'].append(dict(role='assistant',content=[dict(type='output_text',text=t) for t in flattened]))
     body['input'].extend(dict(type='function_call_output',call_id=c['call_id'],output='Error: command failed with exit code1' if turn==0 else 'backup data read successfully') for c in calls)
    write(pre/'responses.json',replies)
   stages=[json.loads(l) for l in (pre/'research_replies.jsonl').read_text().splitlines()]
   plans=[x['progress_plan'] for x in stages if 'progress_plan' in x]
   assert plans and plans[0]['thought_parameters']['temperature']==.6
   assert plans[0]['thought_parameters']['presence_penalty']==0 and not plans[0]['split']
   assert any(x['state']['active'] and x['split'] for x in plans[1:])
   write(pre/'verification.json',dict(at=time.time(),passed=True,model=j['served_model'],valid_tool_round_trips=True,base_anchor_verified=True,feedback_recovery_verified=True))
  finally:
   child.terminate();child.wait(timeout=30)
 else:
  env=dict(os.environ,PYTHONPATH=str(R),AGENTBAY_LOG_LEVEL='CRITICAL',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 write(D/'status.json',dict(at=time.time(),phase='full81_running',planned=81,preflight_passed=True,concurrency=4))
 for attempt in range(1,4):
  m=read(D/'fcd_full81/manifest.json');valid=sum(bool(x.get('valid')) for x in m.get('rows',[]))
  if valid==81:break
  with (D/'fcd_full81/runner.log').open('ab') as log:
   child=subprocess.Popen([str(PY),str(R/'scripts/run_experiment_job_round509.py'),'--job',str(D/'fcd_full81/job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
  while child.poll() is None:
   rows=read(D/'fcd_full81/manifest.json').get('rows',[]);valid=[x for x in rows if x.get('valid')]
   write(D/'status.json',dict(at=time.time(),phase='full81_running',preflight_passed=True,planned=81,completed=len(valid),mean=sum(x['reward'] for x in valid)/len(valid) if valid else None,concurrency=4,runner_pid=child.pid,infrastructure_cohort=attempt));time.sleep(15)
  child.wait()
 rows=read(D/'fcd_full81/manifest.json').get('rows',[]);valid=[x for x in rows if x.get('valid')]
 write(D/'status.json',dict(at=time.time(),phase='complete' if len(valid)==81 else 'needs_attention',preflight_passed=True,planned=81,completed=len(valid),mean=sum(x['reward'] for x in valid)/81,full_successes=sum(x['reward']==1 for x in valid)))
if __name__=='__main__':
 try:main()
 except Exception as e:
  write(D/'status.json',dict(at=time.time(),phase='needs_attention',error_type=type(e).__name__,error=str(e)[:500]));raise
