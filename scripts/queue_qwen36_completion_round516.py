"""Run user-authorized full experiments; adopt active continuations unchanged."""
import fcntl,json,os,subprocess,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen36_completion_round516_20261105';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def main():
 reg=read(D/'registration.json');env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RESEARCH_BACKGROUND_JOB='1');children={};starts={}
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   rows=[]
   for j in reg['jobs']:
    f=Path(j['folder']);v=outcomes(f);n=len(v);stage='complete' if n==j['planned'] else 'pending'
    if stage!='complete':
     if j['id'] in children and children[j['id']].poll() is None:stage='running'
     else:
      with (f/'coordinator.lock').open('a') as check:
       try:fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
       except BlockingIOError:stage='adopt_existing_runner'
      if stage=='pending':
       if starts.get(j['id'],0)>=2:stage='needs_attention'
       else:
        with (f/'completion516.log').open('a') as log:
         p=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'completion516_supervisor.json'),'--',str(PY),str(R/'scripts'/j['runner']),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        children[j['id']]=p;starts[j['id']]=starts.get(j['id'],0)+1;stage='running'
    rows.append(dict(id=j['id'],role=j['role'],stage=stage,completed=n,planned=j['planned'],mean=sum(x['score'] for x in v.values())/n if n else None,fully_correct=sum(x['score']>=1 for x in v.values()),starts=starts.get(j['id'],0)))
   active={k:p.pid for k,p in children.items() if p.poll() is None};write(D/'status.json',dict(at=time.time(),jobs=rows,active=active,original_experiments_stopped=False))
   if all(j['stage'] in ['complete','needs_attention'] for j in rows) and not active:break
   time.sleep(20)
  for p in children.values():p.wait()
  write(D/'terminal.json',dict(at=time.time(),jobs=rows,original_experiments_stopped=False))
if __name__=='__main__':main()
