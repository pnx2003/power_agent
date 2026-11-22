"""Frozen samplers/author baselines with common request slots and correct task IDs."""
import asyncio,fcntl,importlib,json,os,random,sys,time
import httpx
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');RUN=ROOT/'artifacts/experiment_completion_round480_20261101'
JOB=json.loads(Path(os.environ['RESEARCH_JOB_FILE']).read_text());SOURCE=Path(JOB['source'])
sys.path.insert(0,str(SOURCE))
import scripts,power_agent
scripts.__path__=[str(SOURCE/'scripts'),str(ROOT/'scripts'),*scripts.__path__]
power_agent.__path__=[str(SOURCE/'power_agent'),str(ROOT/'power_agent'),*power_agent.__path__]
from power_agent import progress_sampling_round355 as sampling
from power_agent.main_experiment_components_round404 import install
install(sampling)
from scripts import research_sampling_gateway_round326 as host
core,transport=host.core,host.transport
is_paper=JOB['policy'] in ['sentry_author','gwa_author','sentinel_author']
if JOB['evaluation_benchmark']=='clawarena_audio':
 core.SCENARIOS=list(JOB['all_audio_tasks'])
 if getattr(transport,'SCENARIOS',None) is not None:transport.SCENARIOS=list(JOB['all_audio_tasks'])
if JOB['tag']=='qwen35':
 ENDPOINTS={'local':'http://109.22.117.207:18600','141':'http://109.22.128.141:18600'}
 SLOTS=ROOT/'artifacts/automationbench_search_round468_20261101/request_slots';CAP=12
elif JOB['tag']=='qwen36':ENDPOINTS={'141':'http://109.22.128.141:8000'};SLOTS=RUN/'request_slots';CAP=12
else:ENDPOINTS={'glm145':'http://109.22.128.145:8000'};SLOTS=RUN/'request_slots';CAP=32
transport.ready_backends=lambda:list(ENDPOINTS.values())
physical=host.original_physical if is_paper else core.physical
_load_cache={}
_load_lock=asyncio.Lock()
async def ordered_hosts(client,audit):
 hosts=list(ENDPOINTS)
 if JOB['tag']!='qwen35':return hosts
 async with _load_lock:
  if time.monotonic()-_load_cache.get('at',0)>.75:
   async def probe(name):
    try:
     response=await client.get(ENDPOINTS[name]+'/get_load',timeout=3)
     response.raise_for_status();rows=response.json()
     if not rows:return name,float('inf')
     count=sum(row.get('running_details',{}).get('num_reqs',row.get('num_reqs',0))+(row.get('num_waiting_reqs',0) or 0) for row in rows)
     return name,count
    except (httpx.HTTPError,ValueError):
     return name,float('inf')
   _load_cache.update(at=time.monotonic(),loads=dict(await asyncio.gather(*(probe(h) for h in hosts))))
 loads=_load_cache.get('loads',{})
 return sorted(hosts,key=lambda h:(loads.get(h,float('inf')),h!='141'))
async def bounded(client,path,payload,audit):
 hosts=await ordered_hosts(client,audit)
 selected=None
 while selected is None:
  for h in hosts:
   if time.time()>=1793581200 and h in ['153','155','140','154']:continue
   for i in range(CAP):
    f=(SLOTS/f'host_{h}_{i}').open('a')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:f.close();continue
    selected=f;endpoint=ENDPOINTS[h];break
   if selected:break
  if selected is None:await asyncio.sleep(.1)
 token=transport.backend_context.set(endpoint)
 try:return await physical(client,path,payload,audit)
 finally:transport.backend_context.reset(token);selected.close()
core.physical=bounded
if is_paper:
 # The author actor starts from the fixed native actor, without our recovery.
 core.manager=host.original_manager
 importlib.import_module('scripts.paper_baseline_gateway_round401')
elif JOB.get('automation468'):
 from power_agent.automationbench_feedback_round468 import Adapter
 host.progress_adapter=Adapter(JOB['automation468'])
original=core.manager
if JOB['evaluation_benchmark']=='automationbench':
 inventory=json.loads((ROOT/'artifacts/automationbench_search_round468_20261101/inventory.json').read_text());names={t['user']:t['name'] for t in inventory['tasks']}
else:names=None
async def identified(client,body,arm,audit):
 if names is not None:
  user=next(m['content'] for m in body['messages'] if m['role']=='user')
  if isinstance(user,list):user=''.join(x.get('text','') for x in user)
  audit=dict(audit,scenario=names[user],evaluation_benchmark='automationbench')
 else:
  from power_agent.clawarena_scenario_round466 import identify_scenario
  scene=identify_scenario(body['messages'],JOB['all_audio_tasks'])
  if scene:audit=dict(audit,scenario=scene)
 return await original(client,body,arm,audit)
core.manager=identified
if __name__=='__main__':
 import uvicorn
 uvicorn.run(host.gateway.app,host='127.0.0.1',port=int(os.environ['RESEARCH_GATEWAY_PORT']),log_level='warning')
