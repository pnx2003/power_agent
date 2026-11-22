"""Finish the exact GLM Skills recipe on all81 Qwen3.5 tasks, reusing valid rows."""
import concurrent.futures,fcntl,json,os,signal,socket,subprocess,time
from pathlib import Path
import httpx
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';BASE=A/'exploration_window_round509_20261103/jobs';D=A/'qwen35_matched_skills_round514_20261105';PY=A/'clawarena_team_env_round305/bin/python';ENDPOINTS=['http://109.22.128.141:18600','http://109.22.128.168:18600','http://109.22.128.147:18600']
def read(p):return json.loads(Path(p).read_text()) if Path(p).exists() else {}
def write(p,v):
 t=p.with_name(p.name+'.tmp514');t.write_text(json.dumps(v,indent=2));t.replace(p)
def valid(f):return {r['task']:float(r['reward']) for r in read(f/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None}
def held(f):
 with (f/'coordinator.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);return False
  except BlockingIOError:return True
def stop_matching(f):
 stopped=[]
 for state in f.glob('*supervisor*.json'):
  s=read(state);pid=s.get('supervisor_pid');cmd=Path(f'/proc/{pid}/cmdline')
  if pid and cmd.exists() and str(state).encode() in cmd.read_bytes().split(b'\0') and b'process_supervisor_round457.py' in cmd.read_bytes():
   stat=Path(f'/proc/{pid}/stat')
   if stat.exists() and stat.read_text().rsplit(')',1)[1].split()[0]!='Z':os.kill(pid,signal.SIGTERM);stopped.append(pid)
 return stopped
def transfer_idle_workers(f,count):
 if (f/'manifest.json').exists():return 0
 previous=f/'fresh_worker_origin';(previous/'private').mkdir(parents=True,exist_ok=True);workers=read(previous/'retry_controller_round315.json').get('workers',{})
 from power_agent.skills_vm_pool_round376 import locked
 candidate_folders=set()
 for run in ['exploration_window_round509_20261103','sampling_continuation_round511_20261105','capacity_backfill_round512_20261105']:
  for j in read(A/run/'registration.json').get('jobs',[]):
   if j.get('benchmark')=='skillsbench':candidate_folders.add(Path(j['folder']))
 target_folders={BASE/f'qwen35_skillsbench_coupled_recovery_{phase}_s111' for phase in ('pilot','confirmation','remaining')}
 candidates=[]
 for source in sorted(candidate_folders-target_folders):
  manifest=read(source/'manifest.json').get('rows',[])
  for name,w in read(source/'retry_controller_round315.json').get('workers',{}).items():
   sid=w.get('session_id');cfg=source/'private'/(name+'.json')
   if w.get('phase')!='finished' or not sid or not cfg.exists() or any(r.get('phase')=='running' and r.get('worker')==name for r in manifest):continue
   candidates.append((source,sid,cfg))
 with locked() as pool:
  for source,sid,cfg in candidates:
   if len(workers)>=count:break
   owner=pool['sessions'].get(sid,{}).get('owner')
   if owner not in (None,str(source),'primary-pool'):continue
   name='thought05-'+str(len(workers));pool['sessions'][sid]=dict(source=str(source),owner=str(f));workers[name]=dict(session_id=sid);p=previous/'private'/(name+'.json');p.write_text(cfg.read_text());p.chmod(0o600)
 write(previous/'retry_controller_round315.json',dict(workers=workers));return len(workers)
def main():
 D.mkdir(exist_ok=True);env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',AGENTBAY_LOG_LEVEL='CRITICAL',RESEARCH_BACKGROUND_JOB='1')
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  def verify(endpoint):
   with httpx.Client(trust_env=False,timeout=10) as c:
    info=c.get(endpoint+'/get_model_info');info.raise_for_status();model=info.json().get('model_path','');assert 'Qwen3.5-35B-A3B' in model,(endpoint,model);c.get(endpoint+'/health').raise_for_status();return dict(endpoint=endpoint,model_path=model)
  with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:verified=list(pool.map(verify,ENDPOINTS))
  reference=read(BASE/'glm_skillsbench_coupled_recovery_pilot_s111/job.json');jobs=[];stopped=[];preserved={}
  glm_tasks={}
  for phase in ('pilot','confirmation','remaining'):glm_tasks.update(valid(BASE/f'glm_skillsbench_coupled_recovery_{phase}_s111'))
  for phase in ('pilot','confirmation','remaining'):
   f=BASE/f'qwen35_skillsbench_coupled_recovery_{phase}_s111';spec=read(f/'job.json');preserved[phase]=valid(f);stopped+=stop_matching(f)
   assert spec['skills509']==reference['skills509'];assert spec['progress_profile']==reference['progress_profile']
   # Same per-task seed indices, sampler and budgets; only scheduling changes.
   priority=[t for t in spec['tasks'] if t in glm_tasks];other=[t for t in spec['tasks'] if t not in glm_tasks]
   spec.update(tasks=priority+other,endpoint=ENDPOINTS[0],endpoints=ENDPOINTS,concurrency=12,environment_preparation_limit=6,gateway_script=str(R/'scripts/experiment_gateway_round509.py'),slot_directory=str(D/'request_slots'))
   with socket.socket() as sock:sock.bind(('0.0.0.0',0));spec['port']=sock.getsockname()[1]
   write(f/'job.json',spec);jobs.append(dict(phase=phase,folder=str(f),spec=str(f/'job.json'),planned=len(spec['tasks']),reused_workers=transfer_idle_workers(f,12)))
  write(D/'registration.json',dict(at=time.time(),jobs=jobs,endpoints=verified,config=reference['skills509'],profile=reference['progress_profile'],preserved={k:len(v) for k,v in preserved.items()},glm_completed_tasks_at_admission=sorted(glm_tasks),stopped_only_matching_cohort_supervisors=stopped,protocol='Latest user explicitly requests rapid completion of the exact GLM configuration on Qwen3.5. Finish all81; prioritize tasks with existing GLM outcomes. This dedicated completion job continues until the requested comparison is filled, independently of the old supplementary39h window. Three existing phase folders are retained, with first-valid outcomes and running attempt files unchanged. Canonical81 seed indices and seed111 unchanged. No pilot qualification gate for this explicitly requested replication. No changes to other experiments or model services. At most12 VM workers per phase, shared12 physical slots per endpoint, three Qwen3.5 endpoints.'))
  children={};empty={};launched_n={};retry={};starts={}
  while True:
   values={j['phase']:valid(Path(j['folder'])) for j in jobs};combined={}
   for v in values.values():combined.update(v)
   rows=[]
   for j in jobs:
    phase=j['phase'];f=Path(j['folder']);p=children.get(phase)
    if p and p.poll() is not None:
     p.wait();empty[phase]=empty.get(phase,0)+1 if len(values[phase])==launched_n[phase] else 0;del children[phase]
    live=phase in children or held(f)
    if len(values[phase])<j['planned'] and not live and time.time()>=retry.get(phase,0) and empty.get(phase,0)<3:
     with (f/'matched514.log').open('a') as log:
      p=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'matched514_supervisor.json'),'--',str(PY),str(R/'scripts/run_experiment_job_round509.py'),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
     children[phase]=p;starts[phase]=starts.get(phase,0)+1;launched_n[phase]=len(values[phase]);retry[phase]=time.time()+120;live=True
    rows.append(dict(phase=phase,completed=len(values[phase]),planned=j['planned'],running=live,starts=starts.get(phase,0),empty_restarts=empty.get(phase,0)))
   qglm={}
   for phase in ('pilot','confirmation','remaining'):qglm.update(valid(BASE/f'glm_skillsbench_coupled_recovery_{phase}_s111'))
   matched=set(qglm)&set(combined)
   write(D/'status.json',dict(at=time.time(),completed=len(combined),planned=81,mean=sum(combined.values())/len(combined) if combined else None,fully_correct=sum(v>=1-1e-9 for v in combined.values()),matched_glm_completed=len(matched),glm_completed=len(qglm),jobs=rows,phase='complete' if len(combined)==81 else 'running'))
   if len(combined)==81:break
   if not any(x['running'] for x in rows) and all(x['completed']==x['planned'] or x['empty_restarts']>=3 for x in rows):
    write(D/'needs_attention.json',dict(at=time.time(),jobs=rows,reason='Three consecutive infrastructure restarts without new valid outcomes; no score-based retries.'));break
   time.sleep(20)
  for p in children.values():p.wait()
  write(D/'terminal.json',dict(at=time.time(),completed=len(combined),planned=81,phase='complete' if len(combined)==81 else 'needs_attention',model_services_preserved=True))
if __name__=='__main__':main()
