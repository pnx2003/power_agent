"""Complete promising Auto confirmations and pending GLM pilots using spare capacity."""
import fcntl,json,os,signal,socket,subprocess,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'automation_backfill_round517_20261105';PY=A/'clawarena_team_env_round305/bin/python';ENDPOINTS=['http://109.22.128.141:18600','http://109.22.128.168:18600','http://109.22.128.147:18600']
def read(p):return json.loads(Path(p).read_text()) if Path(p).exists() else {}
def write(p,v):
 t=p.with_name(p.name+'.tmp517');t.write_text(json.dumps(v,indent=2));t.replace(p)
def held(f):
 with (f/'coordinator.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);return False
  except BlockingIOError:return True
def prepare():
 D.mkdir(exist_ok=True)
 if (D/'registration.json').exists():return read(D/'registration.json')
 sources=[
  A/'exploration_window_round509_20261103/jobs/qwen35_automationbench_cool_action04_confirmation_s111',
  A/'sampling_continuation_round511_20261105/jobs/qwen35_automationbench_late_cooling_confirmation_s111',
  A/'capacity_backfill_round512_20261105/jobs/qwen35_automationbench_reason08_action05_confirmation_s111',
  A/'sampling_continuation_round511_20261105/jobs/glm_automationbench_action_stall3_pilot_s111',
  A/'capacity_backfill_round512_20261105/jobs/glm_automationbench_reason085_action045_pilot_s111',
  A/'capacity_backfill_round512_20261105/jobs/glm_automationbench_reason09_action05_pilot_s111']
 jobs=[]
 for f in sources:
  j=read(f/'job.json');before=dict(j);j['feedback511']='round511' in j.get('gateway_script','');j['concurrency']=6 if j['tag']=='qwen35' else 4
  if j['tag']=='qwen35':j.update(endpoint=ENDPOINTS[0],endpoints=ENDPOINTS,slot_directory=str(A/'qwen35_matched_skills_round514_20261105/request_slots'),backfill_slots=8,backfill_load_ceiling=10)
  write(f/'before_backfill517.json',before);write(f/'job.json',j);jobs.append(dict(id=j['id'],tag=j['tag'],folder=str(f),spec=str(f/'job.json'),planned=len(j['tasks']),benchmark='automationbench',runner='run_automation_backfill_round517.py',role='diagnostic_independent_confirmation' if 'confirmation' in f.name else 'complete_registered_pilot'))
 # GLM's successful Skills recipe has ten remaining cases; finish them unchanged.
 for phase in ('confirmation','remaining'):
  f=A/f'exploration_window_round509_20261103/jobs/glm_skillsbench_coupled_recovery_{phase}_s111';j=read(f/'job.json');j.update(concurrency=6,environment_preparation_limit=4);write(f/'job.json',j);jobs.append(dict(id=j['id'],tag='glm',folder=str(f),spec=str(f/'job.json'),planned=len(j['tasks']),benchmark='skillsbench',runner='run_experiment_job_round509.py',role='complete_promising_glm_skills'))
 reg=dict(at=time.time(),jobs=jobs,protocol='Latest user requests filling idle capacity with AutomationBench. Qwen diagnostic confirmation candidates previously beat Base but did not beat original main/Sentry; do not claim superiority. Finish fixed disjoint48 confirmations. Existing first-valid outcomes retained. Qwen Auto shares urgent Skills per-host12 physical slots; Auto uses only slot indices0..7, reserving8..11 exclusively for Skills, and admits no new request when observed host load>=10. Existing Skills task budgets, seeds, prompts and model service unchanged. Three existing GLM Auto pilots resumed missing-only, at most two concurrent Auto cohorts; finish exact successful GLM Skills configuration in parallel. Stop each cohort on completion or three consecutive empty infrastructure restarts.')
 write(D/'registration.json',reg);return reg
def values(j):
 f=Path(j['folder'])
 if j['benchmark']=='automationbench':return {k:v['score'] for k,v in outcomes(f).items()}
 return {r['task']:r['reward'] for r in read(f/'manifest.json').get('rows',[]) if r.get('valid')}
def main():
 reg=prepare();children={};starts={};empty={};before={};retry={};env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',AGENTBAY_LOG_LEVEL='CRITICAL')
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   vs={j['id']:values(j) for j in reg['jobs']};rows=[]
   for j in reg['jobs']:
    key=j['id'];f=Path(j['folder']);n=len(vs[key]);p=children.get(key)
    if p is not None and p.poll() is not None:
     p.wait();empty[key]=empty.get(key,0)+1 if n==before[key] else 0;del children[key]
    live=key in children or held(f)
    if n<j['planned'] and not live and time.time()>=retry.get(key,0) and empty.get(key,0)<3:
     glm_auto=sum(x['id'] in children for x in reg['jobs'] if x['tag']=='glm' and x['benchmark']=='automationbench')
     if j['tag']!='glm' or j['benchmark']!='automationbench' or glm_auto<2:
      spec=read(j['spec'])
      with socket.socket() as sock:sock.bind(('0.0.0.0',0));spec['port']=sock.getsockname()[1]
      write(Path(j['spec']),spec)
      with (f/'backfill517.log').open('a') as log:p=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'backfill517_supervisor.json'),'--',str(PY),str(R/'scripts'/j['runner']),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
      children[key]=p;starts[key]=starts.get(key,0)+1;before[key]=n;retry[key]=time.time()+120;live=True
    rows.append(dict(id=key,tag=j['tag'],benchmark=j['benchmark'],completed=n,planned=j['planned'],mean=sum(vs[key].values())/n if n else None,running=live,starts=starts.get(key,0),empty_restarts=empty.get(key,0)))
   write(D/'status.json',dict(at=time.time(),jobs=rows,skills_qwen_primary=True))
   if all(x['completed']>=x['planned'] or x['empty_restarts']>=3 for x in rows) and not children:break
   time.sleep(20)
  for p in children.values():p.wait()
  write(D/'terminal.json',dict(at=time.time(),jobs=rows,model_services_preserved=True))
if __name__=='__main__':main()
