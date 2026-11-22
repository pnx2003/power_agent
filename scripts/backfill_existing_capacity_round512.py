"""Backfill existing Qwen141 and GLM capacity without disturbing full evaluations."""
import fcntl,json,os,signal,socket,subprocess,time
from pathlib import Path
import httpx
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'capacity_backfill_round512_20261105';PY=A/'clawarena_team_env_round305/bin/python'
def read(p):return json.loads(Path(p).read_text()) if Path(p).exists() else {}
def write(p,v):p.write_text(json.dumps(v,indent=2))
def prepare():
 if (D/'registration.json').exists():return read(D/'registration.json')
 D.mkdir(exist_ok=True);old=read(A/'exploration_window_round509_20261103/registration.json');new=read(A/'sampling_continuation_round511_20261105/registration.json');jobs=[]
 specs=[('qwen35','automationbench','reason08_action05',dict(thought_anchor=.8,action_anchor=.5,thought_presence_anchor=.05,delta=.45,presence=.25,window=2,precision=.4)),('qwen35','automationbench','reason075_action045',dict(thought_anchor=.75,action_anchor=.45,thought_presence_anchor=0.,delta=.4,presence=.2,window=1,precision=.35)),('glm','automationbench','reason085_action045',dict(thought_anchor=.85,action_anchor=.45,thought_presence_anchor=.05,delta=.4,presence=.15,window=1,precision=.35,action_cooling=.15)),('glm','automationbench','reason09_action05',dict(thought_anchor=.9,action_anchor=.5,thought_presence_anchor=.05,delta=.3,presence=.2,window=2,precision=.4,action_cooling=.15)),('glm','skillsbench','coupled_mid',dict(thought_anchor=.6,action_anchor=.6,delta=.45,presence=.25,window=2,precision=.3,action_cooling=.25))]
 for tag,bench,variant,c in specs:
  template=read(next(j['spec'] for j in new['jobs'] if j['tag']==tag and j['benchmark']==bench and j['phase']=='pilot'))
  for phase,ts in (old['auto_phases'] if bench=='automationbench' else old['skills_phases']).items():
   f=D/'jobs'/f'{tag}_{bench}_{variant}_{phase}_s111';f.mkdir(parents=True,exist_ok=True);j=dict(template,id=f.name,folder=str(f),tasks=ts,port=0,concurrency=4)
   endpoint='http://109.22.128.141:18600' if tag=='qwen35' else 'http://109.22.128.145:8000';j.update(endpoint=endpoint,endpoints=[endpoint],slot_directory=str(D/(tag+'_slots')))
   if bench=='automationbench':j['automation468']=dict(j['automation468'],**c)
   else:j['skills509']=c;j['progress_profile']['window']=c['window']
   write(f/'job.json',j);jobs.append(dict(id=f.name,tag=tag,benchmark=bench,variant=variant,phase=phase,folder=str(f),spec=str(f/'job.json'),planned=len(ts),tasks=ts,endpoint=endpoint))
 reg=dict(at=time.time(),deadline_epoch=old['deadline_epoch'],jobs=jobs,protocol='Existing local Qwen3.6 is already GPU-saturated and remains on original evaluations. Backfill Qwen141 and GLM only, same fixed task splits and budgets, first valid outcomes retained. No service restarts; pilot and disjoint confirmation before full. At most two extra Auto jobs per model plus one GLM Skills cohort; actual admission waits for measured request headroom.')
 write(D/'registration.json',reg);return reg
def values(j):
 f=Path(j['folder'])
 if j['benchmark']=='automationbench':return {t:v['score'] for t,v in outcomes(f).items()}
 return {r['task']:r['reward'] for r in read(f/'manifest.json').get('rows',[]) if r.get('valid')}
def main():
 reg=prepare();children={};starts={};retry={};env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL')
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while time.time()<reg['deadline_epoch']:
   vs={j['id']:values(j) for j in reg['jobs']};controls={}
   for line in (R/'paper/feedback_conditioned_sampling/data/task_results.jsonl').open():
    x=json.loads(line);controls.setdefault((x['model'],x['benchmark'],x['method']),{})[x['task']]=x['score']
   def qualifies(j):
    v=vs[j['id']];bench='AutomationBench' if j['benchmark']=='automationbench' else 'SkillsBench'
    if len(v)!=j['planned']:return False
    for label in ('Base','FCD'):
     c=controls.get((j['tag'],bench,label),{});ts=set(v)&set(c)
     if len(ts)!=j['planned'] or sum(v[t]-c[t] for t in ts)<=0 or sum(v[t]>=1-1e-9 for t in ts)<sum(c[t]>=1-1e-9 for t in ts):return False
    return True
   loads={}
   for tag,endpoint in [('qwen35','http://109.22.128.141:18600'),('glm','http://109.22.128.145:8000')]:
    headers={}
    if tag=='glm':headers['Authorization']='Bearer '+read('/cpfs01/pnx/.codex_lhy/glm145_probe_private.json')['key']
    try:
     with httpx.Client(trust_env=False,timeout=5,headers=headers) as c:
      c.get(endpoint+'/health').raise_for_status();r=c.get(endpoint+'/get_load');r.raise_for_status();data=r.json();loads[tag]=sum(x.get('num_reqs',0) for x in data) if data is not None else None
    except httpx.HTTPError:loads[tag]=-1
   for j in reg['jobs']:
    key=j['id'];p=children.get(key)
    if p is not None and p.poll() is not None:p.wait();del children[key]
    if len(vs[key])>=j['planned'] or key in children or starts.get(key,0)>=2 or time.time()<retry.get(key,0):continue
    group=[x for x in reg['jobs'] if x['tag']==j['tag'] and x['benchmark']==j['benchmark'] and x['variant']==j['variant']]
    if j['phase']=='confirmation' and not qualifies(next(x for x in group if x['phase']=='pilot')):continue
    if j['phase']=='remaining' and not qualifies(next(x for x in group if x['phase']=='confirmation')):continue
    count=sum(x['id'] in children for x in reg['jobs'] if x['tag']==j['tag'] and x['benchmark']==j['benchmark'])
    if count>=(2 if j['benchmark']=='automationbench' else 1):continue
    load=loads[j['tag']];cap=12 if j['tag']=='qwen35' else 32
    if load==-1 or load is not None and load+4>cap:continue
    spec=read(j['spec']);f=Path(j['folder'])
    with socket.socket() as sock:sock.bind(('0.0.0.0',0));spec['port']=sock.getsockname()[1]
    write(Path(j['spec']),spec)
    if j['benchmark']=='skillsbench':
     from scripts.queue_sampling_continuation_round511 import reuse_workers
     reuse_workers(j)
    with (f/'backfill512.log').open('a') as log:p=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'backfill512_supervisor.json'),'--',str(PY),str(R/'scripts/run_continuation_job_round511.py'),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    children[key]=p;starts[key]=starts.get(key,0)+1;retry[key]=time.time()+180
    if loads[j['tag']] is not None:loads[j['tag']]+=4
   rows=[dict(id=j['id'],endpoint=j['endpoint'],completed=len(vs[j['id']]),planned=j['planned'],running=j['id'] in children,starts=starts.get(j['id'],0)) for j in reg['jobs'] if vs[j['id']] or j['id'] in children or starts.get(j['id'])]
   write(D/'status.json',dict(at=time.time(),deadline_epoch=reg['deadline_epoch'],loads_after_admission=loads,jobs=rows,local_model_already_saturated=True))
   time.sleep(30)
  for p in children.values():
   if p.poll() is None:p.send_signal(signal.SIGTERM)
  for p in children.values():p.wait()
  write(D/'terminal.json',dict(at=time.time(),deadline_reached=True,model_services_preserved=True))
if __name__=='__main__':main()
