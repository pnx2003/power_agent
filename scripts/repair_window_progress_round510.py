"""Use the remaining authorized window without retrying exhausted TB batches."""
import fcntl,json,os,signal,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'exploration_window_round509_20261103';OUT=A/'window_recovery_round510_20261105';PY=A/'clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,v):p.write_text(json.dumps(v,indent=2))
def held(f):
 with (f/'coordinator.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);return False
  except BlockingIOError:return True
def main():
 OUT.mkdir(exist_ok=True);reg=read(D/'registration.json');deadline=reg['deadline_epoch'];env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL');children={};guards=[]
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 with (OUT/'queue.lock').open('a') as rootlock:
  fcntl.flock(rootlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  paused=[]
  for j in reg['jobs']:
   if j['benchmark']!='terminalbench':continue
   f=Path(j['folder']);lock=(f/'coordinator.lock').open('a')
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:lock.close();continue
   guards.append(lock);meta=dict(at=time.time(),reason='Verifier dependency preparation failed and finite attempt budget exhausted. Pause empty coordinator retries; retain all raw attempts and scores. This is incomplete, not scored as complete.',deadline_epoch=deadline);write(f/'infrastructure_pause510.json',meta);paused.append(j['id'])
  chosen=[]
  for bench,variants in [('automationbench',['cool_action04','reason07_no_clean_penalty']),('skillsbench',['coupled_recovery','phase08_05'])]:
   chosen.extend(j for j in reg['jobs'] if j['tag']=='qwen35' and j['benchmark']==bench and j['variant'] in variants and j['phase']=='pilot')
  glm=next(j for j in reg['jobs'] if j['tag']=='glm' and j['benchmark']=='skillsbench' and j['variant']=='coupled_recovery' and j['phase']=='remaining')
  chosen.insert(0,glm)
  # Completed cohorts can transfer prepared VMs; live cohorts are excluded.
  donors=[]
  for j in reg['jobs']:
   if j['benchmark']!='skillsbench':continue
   f=Path(j['folder']);m=read(f/'manifest.json').get('rows',[])
   if not m or not all(r.get('valid') for r in m) or held(f):continue
   for name,w in read(f/'retry_controller_round315.json').get('workers',{}).items():
    cfg=f/'private'/(name+'.json')
    if w.get('phase')=='finished' and w.get('session_id') and cfg.exists():donors.append((f,name,w,cfg))
  transferred=[]
  for j in chosen:
   f=Path(j['folder']);spec=read(Path(j['spec']))
   if j['benchmark']=='skillsbench' and not (f/'manifest.json').exists():
    count=12 if j['tag']=='glm' else 4;spec.update(concurrency=count,environment_preparation_limit=4)
    prev=f/'fresh_worker_origin';(prev/'private').mkdir(parents=True,exist_ok=True);workers={}
    for i in range(min(count,len(donors))):
     source,name,w,cfg=donors.pop(0);identifier='thought05-'+str(i);state=dict(session_id=w['session_id']);workers[identifier]=state
     dest=prev/'private'/(identifier+'.json');dest.write_text(cfg.read_text());dest.chmod(0o600)
     from power_agent.skills_vm_pool_round376 import locked
     with locked() as pool:pool['sessions'][w['session_id']]=dict(source=str(source),owner=str(f))
     transferred.append(dict(session_id=w['session_id'],source=str(source),destination=str(f)))
    write(prev/'retry_controller_round315.json',dict(workers=workers))
   Path(j['spec']).write_text(json.dumps(spec,indent=2))
  write(OUT/'registration.json',dict(at=time.time(),deadline_epoch=deadline,jobs=chosen,paused_exhausted_tb=paused,transferred_prepared_workers=transferred,protocol='Existing window deadline unchanged. Existing original/full runs untouched. GLM Skills remaining33 is exploratory continuation of promising pilot+partial confirmation, not a confirmed winner. First valid outcomes including zero retained. New Qwen3.5 exploration resumes after completed Automation ablation; failed TB dependency preparation no longer blocks it.'))
  while time.time()<deadline:
   rows=[]
   for j in chosen:
    f=Path(j['folder']);key=j['id']
    if j['benchmark']=='skillsbench':n=sum(bool(r.get('valid')) for r in read(f/'manifest.json').get('rows',[]))
    else:
     from scripts.assess_automation_tuning_round493 import outcomes
     n=len(outcomes(f))
    busy=held(f)
    if n<j['planned'] and not busy and key not in children:
     with (f/'recovery510.log').open('a') as log:
      children[key]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'recovery510_supervisor.json'),'--',str(PY),str(R/'scripts'/j['runner']),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    p=children.get(key);rows.append(dict(id=key,completed=n,planned=j['planned'],running=busy or bool(p and p.poll() is None)))
   write(OUT/'status.json',dict(at=time.time(),deadline_epoch=deadline,jobs=rows,paused_exhausted_tb=paused))
   for p in children.values():
    if p.poll() is not None:p.wait()
   time.sleep(30)
  for p in children.values():
   if p.poll() is None:p.send_signal(signal.SIGTERM)
  for p in children.values():p.wait()
  for lock in guards:lock.close()
  write(OUT/'terminal.json',dict(at=time.time(),deadline_reached=True,model_services_preserved=True))
if __name__=='__main__':main()
