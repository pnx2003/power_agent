"""Validate the dedicated service after DLC schedules it, without changing other jobs."""
import json,os,subprocess,time,urllib.request
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');RUN=ROOT/'artifacts/gemma_remote_round477_20261101';JOB='dlc135b85n4s0zm9'
OP=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def write(value):
 value['at']=time.time();p=RUN/'status.tmp';p.write_text(json.dumps(value,indent=2));p.replace(RUN/'status.json')
def main():
 for k in list(os.environ):
  if k.lower() in ['http_proxy','https_proxy','all_proxy']:os.environ.pop(k)
 while True:
  p=subprocess.run(['aliyun','pai-dlc','GET',f'/api/v1/jobs/{JOB}'],capture_output=True,text=True,timeout=30)
  if p.returncode:
   write(dict(phase='query_retry',job=JOB,error=p.stderr[:500]));time.sleep(30);continue
  j=json.loads(p.stdout);(RUN/'job.json').write_text(json.dumps(j,indent=2));state=j['Status']
  if state in ['Failed','Stopped','Deleted']:
   write(dict(phase='deployment_failed',job=JOB,job_status=state));return
  pods=j.get('Pods') or [];ips=[pod.get('Ip') for pod in pods if pod.get('Ip')]
  endpoint='http://'+ips[0]+':18902' if ips else None
  write(dict(phase='waiting_for_service' if endpoint else 'waiting_for_gpu',job=JOB,job_status=state,endpoint=endpoint))
  if endpoint:
   try:
    with OP.open(endpoint+'/health',timeout=3) as response:healthy=response.status==200
   except OSError:healthy=False
   if healthy:
    (RUN/'endpoint.json').write_text(json.dumps(dict(endpoint=endpoint,model='gemma-4-e2b-it-audio',job=JOB),indent=2))
    write(dict(phase='validating_real_audio',job=JOB,endpoint=endpoint))
    env=dict(os.environ,GEMMA_REMOTE_ENDPOINT=endpoint)
    with (RUN/'probe.log').open('a') as log:
     result=subprocess.run([str(ROOT/'artifacts/gemma_audio_round421_20261030/env/bin/python'),str(ROOT/'scripts/probe_gemma_audio_round477.py')],env=env,stdout=log,stderr=log,timeout=1800)
    proof=json.loads((RUN/'probe_result.json').read_text()) if (RUN/'probe_result.json').exists() else {}
    if result.returncode==0 and proof.get('passed'):
     config=dict(provider='openai_compat',model_id='gemma-4-e2b-it-audio',api_base=endpoint+'/v1',api_key='EMPTY',name='gemma-4-e2b-audio-specialist',modalities={'text':True,'audio':4},max_tokens=24000,temperature=.6)
     (RUN/'validated_omni_config.json').write_text(json.dumps(config,indent=2))
    write(dict(phase='validated' if result.returncode==0 and proof.get('passed') else 'validation_failed',job=JOB,endpoint=endpoint,validation=proof));return
  time.sleep(30)
if __name__=='__main__':main()
