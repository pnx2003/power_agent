"""Wait for the requested remote Qwen3.6 endpoint, then rerun both TB2.1 arms."""
import concurrent.futures,json,os,subprocess,threading,time,urllib.request
from pathlib import Path

R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen36_tb21_rerun_round557_20261109'
PY=R/'artifacts/clawarena_team_env_round305/bin/python'
MODEL='Qwen/Qwen3.6-35B-A3B'
OP=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp557');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def get(endpoint,path,timeout=3):
 with OP.open(endpoint+path,timeout=timeout) as response:return json.load(response)
def identify(endpoint):
 models=get(endpoint,'/v1/models').get('data',[])
 if not any(x.get('id','').split('/')[-1].lower()==MODEL.split('/')[-1].lower() for x in models):raise ValueError('Waiting for requested Qwen3.6 checkpoint')
 return endpoint
def preflight(endpoint):
 from tokenizers import Tokenizer
 tok=Tokenizer.from_file('/cpfs01/models/Qwen/Qwen3.6-35B-A3B/tokenizer.json')
 body=dict(input_ids=tok.encode('Hello').ids,sampling_params=dict(max_new_tokens=2,temperature=.6,top_p=.95,top_k=20,presence_penalty=0.,sampling_seed=111),return_logprob=True,return_text_in_logprobs=False,top_logprobs_num=0)
 req=urllib.request.Request(endpoint+'/generate',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with OP.open(req,timeout=45) as response:x=json.load(response)
 assert x.get('meta_info',{}).get('output_token_logprobs'),'Native generation/logprobs unavailable'
 write(D/'preflight.json',dict(at=time.time(),endpoint=endpoint,model=MODEL,passed=True,native_generation_and_output_logprobs=True))
def watch(endpoint):
 while True:
  try:identify(endpoint);state=dict(at=time.time(),ready=[endpoint],model=MODEL)
  except (OSError,ValueError) as error:state=dict(at=time.time(),ready=[],error=type(error).__name__)
  write(D/'backends.json',state);time.sleep(15)
def main():
 env={k:v for k,v in os.environ.items() if k.lower() not in ['http_proxy','https_proxy','all_proxy']};env.update(PYTHONPATH=str(R),PYTHONUNBUFFERED='1',AGENTBAY_LOG_LEVEL='CRITICAL',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 endpoints=[f'http://109.22.128.141:{p}' for p in [8000,18610,18600]]
 while True:
  ready=[]
  with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
   futures={pool.submit(identify,e):e for e in endpoints}
   for f,e in futures.items():
    try:ready.append(f.result())
    except (OSError,ValueError):pass
  if ready:
   endpoint=ready[0]
   try:preflight(endpoint);break
   except (OSError,ValueError,AssertionError):pass
  write(D/'status.json',dict(at=time.time(),phase='waiting_for_qwen36',host='109.22.128.141',model=MODEL,arms=['Base','FCD'],tasks_per_arm=89,concurrency=12));time.sleep(30)
 write(D/'backends.json',dict(at=time.time(),ready=[endpoint],model=MODEL));threading.Thread(target=watch,args=(endpoint,),daemon=True).start()
 children={}
 for name in ['base','fcd']:
  f=D/'jobs'/name;j=read(f/'job.json');j.update(endpoint=endpoint,endpoints=[endpoint]);write(f/'job.json',j)
  with (f/'runner.log').open('ab') as log:children[name]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'supervisor.json'),'--',str(PY),str(R/'scripts/run_qwen36_tb21_job_round557.py'),'--job',str(f/'job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 while True:
  arms={}
  for name,child in children.items():
   s=read(D/'jobs'/name/'terminal_scores.json');p=read(D/'jobs'/name/'progress.json');scores=s.get('scores',{})
   arms[name]=dict(completed=len(scores),planned=89,passed=sum(scores.values()),accuracy=sum(scores.values())/89,active=p.get('active_trials',0),exit_code=child.poll())
  closed=all(child.poll() is not None for child in children.values())
  write(D/'status.json',dict(at=time.time(),phase=('complete' if all(v['completed']==89 for v in arms.values()) else 'needs_attention') if closed else 'running',endpoint=endpoint,model=MODEL,concurrency=12,arms=arms))
  if closed:break
  time.sleep(15)
 for child in children.values():child.wait()
if __name__=='__main__':main()
