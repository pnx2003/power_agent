"""Run the four fixed ablations concurrently within shared inference caps."""
import fcntl,json,os,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/parallel_ablations_round500_20261102';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def main():
 env=dict(os.environ,PYTHONPATH=str(R),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false');children={};reg=read(D/'registration.json')
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for job in reg['jobs']:
   f=Path(job['folder'])
   if read(f/'status.json').get('phase')=='finished':continue
   with (f/'dispatch500.log').open('a') as log:
    p=subprocess.Popen([str(PY),'-u',str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/job['supervisor_file']),'--',str(PY),'-u',str(R/'scripts'/job['runner']),'--job',job['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
   children[job['id']]=p
  while True:
   active={}
   for key,p in children.items():
    if p.poll() is None:active[key]=p.pid
   rows=[dict(id=j['id'],lane=j['lane'],concurrency=j['concurrency'],planned=j['planned'],status=read(Path(j['folder'])/'status.json'),supervisor=read(Path(j['folder'])/j['supervisor_file'])) for j in reg['jobs']]
   t=D/'status.tmp';t.write_text(json.dumps(dict(at=time.time(),phase='running' if active else 'finished_or_needs_attention',active=active,jobs=rows,existing_baselines_and_tuning_preserved=True),indent=2));t.replace(D/'status.json')
   if not active:break
   time.sleep(15)
if __name__=='__main__':main()
