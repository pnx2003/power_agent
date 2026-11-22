"""Queue two formal ablations after current Qwen pilots; preserve existing jobs."""
import fcntl,json,os,subprocess,time,urllib.request
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/automation_ablations_round499_20261102';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def prereq():
 s=read(R/'artifacts/automation_main_local_round490_20261102/status.json')
 pilots=[x for x in s.get('results',[]) if x['model']=='qwen35' and x['phase']=='pilot']
 return len(pilots)==3 and all(x['completed']==x['planned'] for x in pilots),[(x['id'],x['completed'],x['planned']) for x in pilots]
def spare_capacity():
 opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 for endpoint in ('http://109.22.128.141:18600','http://109.22.117.207:18600'):
  try:
   with opener.open(endpoint+'/get_load',timeout=3) as response:rows=json.load(response)
   if rows:
    load=sum(x.get('running_details',{}).get('num_reqs',x.get('num_reqs',0))+(x.get('num_waiting_reqs',0)or 0) for x in rows)
    if load<=8:return True
  except (OSError,ValueError):pass
 return False

def main():
 reg=read(D/'registration.json');env=dict(os.environ,PYTHONPATH=str(R),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   ready,progress=prereq()
   if ready or spare_capacity():break
   write(D/'status.json',dict(at=time.time(),phase='queued_after_current_qwen_pilots',waiting_for=progress,jobs=reg['jobs'],existing_experiments_stopped=0))
   time.sleep(60)
  for job in reg['jobs']:
   f=Path(job['folder']);state=read(f/'status.json')
   if state.get('phase')=='finished':continue
   write(D/'status.json',dict(at=time.time(),phase='running',active=job['id'],concurrency=2,existing_experiments_stopped=0))
   with (f/'run.log').open('a') as log:
    p=subprocess.Popen([str(PY),'-u',str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'supervisor.json'),'--',str(PY),'-u',str(R/'scripts/run_automation_ablation_round499.py'),'--job',job['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
   while p.poll() is None:
    write(D/'status.json',dict(at=time.time(),phase='running',active=job['id'],evaluation=read(f/'status.json'),concurrency=2,existing_experiments_stopped=0));time.sleep(30)
   state=read(f/'status.json')
   if state.get('phase')!='finished':write(D/(job['mode']+'_needs_attention.json'),dict(at=time.time(),code=p.returncode,status=state))
  write(D/'status.json',dict(at=time.time(),phase='finished_or_needs_attention',jobs=[dict(id=j['id'],status=read(Path(j['folder'])/'status.json')) for j in reg['jobs']],existing_experiments_stopped=0))
if __name__=='__main__':main()
