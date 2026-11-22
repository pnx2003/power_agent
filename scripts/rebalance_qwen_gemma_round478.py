"""Drain the two selected hosts, replace their model layout, and verify it."""
import concurrent.futures,fcntl,json,os,subprocess,time,urllib.request
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');RUN=ROOT/'artifacts/qwen_gemma_rebalance_round478_20261101';SLOTS=ROOT/'artifacts/automationbench_search_round468_20261101/request_slots';OP=urllib.request.build_opener(urllib.request.ProxyHandler({}));held={}
def write(name,data):
 p=RUN/name;p.with_suffix('.tmp').write_text(json.dumps(dict(at=time.time(),**data),indent=2));p.with_suffix('.tmp').replace(p)
def api(arguments):
 p=subprocess.run(['aliyun','pai-dlc',*arguments],capture_output=True,text=True,timeout=45)
 if p.returncode:raise RuntimeError(p.stderr[:1200])
 return json.loads(p.stdout)
def get(url,timeout=3):
 try:
  with OP.open(url,timeout=timeout) as response:
   data=response.read();return json.loads(data) if data else {}
 except (OSError,ValueError):return None
def status(phase,**kwargs):write('status.json',dict(phase=phase,**kwargs))
def acquire_auto(host):
 reserved=json.loads((ROOT/'artifacts/automation_concurrency12_round474_20261101/shared_admission.json').read_text())['already_running_other_requests'].get(host,0)
 wanted=12 if host=='141' else 12-reserved
 for index in range(wanted):
  key=(host,index)
  if key in held:continue
  f=(SLOTS/f'host_{host}_{index}').open('a')
  try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:f.close();continue
  held[key]=f
 return sum(k[0]==host for k in held)>=wanted
def release_auto(host):
 for key in list(held):
  if key[0]==host:held.pop(key).close()
def replace(host,old,role):
 deadline=time.monotonic()+1800;quiet=0
 while True:
  slots_ready=acquire_auto(host);load=get(f'http://109.22.128.{host}:18600/get_load')
  idle=bool(load is not None and all(x.get('num_reqs',0)==0 and x.get('num_waiting_reqs',0)==0 for x in load));quiet=quiet+1 if slots_ready and idle else 0
  status('draining',host=host,role=role,slots_held=sum(k[0]==host for k in held),load=load)
  if quiet>=2:break
  if time.monotonic()>deadline:raise RuntimeError(f'{host}: existing requests did not drain; original service preserved')
  time.sleep(2)
 stop=api(['POST',f'/api/v1/jobs/{old}/stop']);write(host+'_stop_response.json',stop)
 for _ in range(120):
  j=api(['GET',f'/api/v1/jobs/{old}','--IsShared','true'])
  if j['Status'] in ['Stopped','Failed','Succeeded']:break
  time.sleep(2)
 else:raise RuntimeError('Old job did not stop: '+old)
 request=json.loads((RUN/(role+'_request.json')).read_text());created=api(['POST','/api/v1/jobs','--body',json.dumps(request)]);new=created['JobId'];write(host+'_replacement.json',dict(old_job=old,new_job=new,role=role,host=host))
 deadline=time.monotonic()+1800
 while time.monotonic()<deadline:
  j=api(['GET',f'/api/v1/jobs/{new}','--IsShared','true']);write(host+'_job.json',j)
  status('loading',host=host,role=role,new_job=new,job_status=j['Status'])
  if j['Status'] in ['Failed','Stopped']:raise RuntimeError(new+': '+j['Status'])
  if j['Status']=='Running' and get(f'http://109.22.128.{host}:18600/health') is not None:
   release_auto(host);break
  time.sleep(5)
 else:raise RuntimeError('Compatibility service did not start: '+new)
 return new
def wait_healthy(url,deadline,phase):
 while time.monotonic()<deadline:
  if get(url) is not None:return
  status(phase,url=url);time.sleep(5)
 raise RuntimeError('Service readiness timeout: '+url)
def completion(endpoint,model):
 payload=dict(model=model,messages=[dict(role='user',content='Reply with OK.')],max_tokens=64,temperature=0)
 request=urllib.request.Request(endpoint+'/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
 with OP.open(request,timeout=180) as response:return json.load(response)
def main():
 for k in list(os.environ):
  if k.lower() in ['http_proxy','https_proxy','all_proxy']:os.environ.pop(k)
 q36=replace('141','dlcgxl8gbuk62vpt','qwen36')
 wait_healthy('http://109.22.128.141:8000/health',time.monotonic()+1800,'loading_qwen36')
 result=completion('http://109.22.128.141:8000','Qwen/Qwen3.6-35B-A3B');write('qwen36_probe.json',result)
 if not result.get('choices'):raise RuntimeError('Qwen3.6 generation failed')
 q35=replace('169','dlc1xhse8bby3ur5','qwen35_gemma')
 wait_healthy('http://109.22.128.169:18601/health',time.monotonic()+1800,'loading_qwen35')
 wait_healthy('http://109.22.128.169:18902/health',time.monotonic()+900,'loading_gemma')
 result=completion('http://109.22.128.169:18600','Qwen/Qwen3.5-35B-A3B');write('qwen35_probe.json',result)
 if not result.get('choices'):raise RuntimeError('Qwen3.5 generation failed')
 status('validating_audio',qwen36_job=q36,qwen35_gemma_job=q35)
 env=dict(os.environ,GEMMA_REMOTE_ENDPOINT='http://109.22.128.169:18902')
 with (RUN/'gemma/probe.log').open('a') as log:
  p=subprocess.run([str(ROOT/'artifacts/gemma_audio_round421_20261030/env/bin/python'),'scripts/probe_gemma_audio_round478.py'],cwd=ROOT,env=env,stdout=log,stderr=log,timeout=1800)
 proof=json.loads((RUN/'gemma/probe_result.json').read_text()) if (RUN/'gemma/probe_result.json').exists() else {}
 if p.returncode or not proof.get('passed'):raise RuntimeError('Gemma real audio/tool validation failed')
 config=dict(provider='openai_compat',model_id='gemma-4-e2b-it-audio',api_base='http://109.22.128.169:18902/v1',api_key='EMPTY',name='gemma-4-e2b-audio-specialist',modalities={'text':True,'audio':4},max_tokens=24000,temperature=.6)
 write('gemma/validated_omni_config.json',config)
 status('validated',qwen36_job=q36,qwen35_gemma_job=q35,qwen36='http://109.22.128.141:8000/v1',qwen35='http://109.22.128.169:18600/v1',gemma=config['api_base'],qwen35_memory_fraction=.40,gemma_memory_fraction=.35,concurrency=12,validation=proof)
if __name__=='__main__':
 try:main()
 except BaseException as e:status('needs_attention',error=repr(e));raise
 finally:
  for f in held.values():f.close()
