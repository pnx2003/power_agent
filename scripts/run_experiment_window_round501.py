"""Start all runnable supplementary jobs once, inside the registered window."""
import fcntl,json,os,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/experiment_window_round501_20261102';PY=R/'artifacts/clawarena_team_env_round305/bin/python';TB=R/'artifacts/qwen35_resume_round482_20261102/tb_python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def main():
 reg=read(D/'registration.json');env=dict(os.environ,PYTHONPATH=str(R),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RESEARCH_BACKGROUND_JOB='1');children={};admitted={}
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for job in reg['jobs']:
   if time.time()>=reg['deadline_epoch']:break
   f=Path(job['folder']);state=read(f/'status.json')
   if state.get('phase')=='finished':admitted[job['id']]='already_complete';continue
   with (f/'coordinator.lock').open('a') as check:
    try:fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:admitted[job['id']]='existing_runner_preserved';continue
   runtime=TB if job['kind']=='tb_baseline_missing' else PY
   with (f/'window501.log').open('a') as log:
    p=subprocess.Popen([str(runtime),str(R/'scripts/process_supervisor_round457.py'),'--state',job['supervisor_state'],'--',str(runtime),str(R/'scripts'/job['runner']),'--job',job['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
   children[job['id']]=p;admitted[job['id']]='launched'
  while True:
   active={k:p.pid for k,p in children.items() if p.poll() is None}
   rows=[dict(id=j['id'],kind=j['kind'],admission=admitted.get(j['id']),status=read(Path(j['folder'])/'status.json'),supervisor=read(Path(j['supervisor_state']))) for j in reg['jobs']]
   p=D/'status.tmp';p.write_text(json.dumps(dict(at=time.time(),phase='running' if active else 'finished_or_needs_attention',deadline_beijing=reg['deadline_beijing'],active=active,jobs=rows),indent=2));p.replace(D/'status.json')
   if not active:break
   time.sleep(15)
if __name__=='__main__':main()
