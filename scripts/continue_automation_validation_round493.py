"""Continue qualified original-method candidates; never signal existing experiments."""
import fcntl,json,os,subprocess,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import assess,read,R,A,D
PY=A/'clawarena_team_env_round305/bin/python'
def alive(job):
 s=read(Path(job['folder'])/'tune_supervisor.json');pid=s.get('supervisor_pid')
 if not pid or s.get('exit_code') is not None:return False
 p=Path('/proc')/str(pid)/'cmdline'
 return p.exists() and b'process_supervisor_round457.py' in p.read_bytes()
def main():
 env=dict(os.environ,PYTHONPATH=str(R),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');children=[]
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 with (D/'continuation.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   for p in children:p.poll()
   children=[p for p in children if p.returncode is None];snapshot=assess();allrows={x['id']:x for x in snapshot['rows']};decisions=[]
   for run,runner in [('automation_main_local_round490_20261102','run_automation_main_round490.py'),('automation_anchor_round492_20261102','run_automation_anchor_round492.py')]:
    jobs=read(A/run/'registration.json')['jobs']
    for model in ('qwen35','glm'):
     pilots=[j for j in jobs if j['model']==model and j['phase']=='pilot' and not j.get('diagnostic')]
     decision=dict(run=run,model=model,stage='await_fixed_pilots');decisions.append(decision)
     if any(allrows[j['id']]['completed']!=j['planned'] for j in pilots):continue
     qualified=[]
     for j in pilots:
      checks=allrows[j['id']]['comparisons'];labels=['Base','FCD']+(['Sentry'] if model=='qwen35' else [])
      if all(checks.get(k,{}).get('n',0)>0 and checks[k].get('delta',0)>0 for k in labels):qualified.append(j)
     if not qualified:decision['stage']='pilot_no_improvement';continue
     winner=max(qualified,key=lambda j:allrows[j['id']]['mean']);decision['winner']=winner['variant']
     confirm=next(j for j in jobs if j['model']==model and j['variant']==winner['variant'] and j['phase']=='confirmation')
     target=confirm;decision['stage']='independent_confirmation'
     if allrows.get(confirm['id'],{}).get('completed',0)==confirm['planned']:
      checks=allrows[confirm['id']]['comparisons']
      if not all(c.get('complete') for c in checks.values()):decision['stage']='await_matched_controls';continue
      if not all(c['delta']>0 for c in checks.values()):decision['stage']='confirmation_no_improvement';continue
      target=next(j for j in jobs if j['model']==model and j['variant']==winner['variant'] and j['phase']=='remaining');decision['stage']='qualified_full_continuation'
     n=allrows.get(target['id'],{}).get('completed',0)
     if n==target['planned']:decision['stage']='full_complete';continue
     if alive(target):decision['running']=True;continue
     f=Path(target['folder'])
     # The existing per-job supervisor lock and runner coordinator lock also
     # prevent duplicate execution if another coordinator reaches this job.
     with (f/'tune.log').open('a') as log:
      p=subprocess.Popen([str(PY),'-u',str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'tune_supervisor.json'),'--',str(PY),'-u',str(R/'scripts'/runner),'--job',target['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
     children.append(p);decision['launched']=target['id']
   p=D/'continuation_status.tmp';p.write_text(json.dumps(dict(at=time.time(),decisions=decisions,existing_processes_stopped=0),indent=2));p.replace(D/'continuation_status.json')
   if not children and all(d['stage'] in ('pilot_no_improvement','confirmation_no_improvement','full_complete') for d in decisions):break
   time.sleep(60)
if __name__=='__main__':main()
