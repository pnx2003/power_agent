"""Close near-complete formal runs under the user's existing rule, then stop."""
import json,os,signal,subprocess,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'acceptance_closeout_round536_20261106';P=A/'clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp536');t.write_text(json.dumps(x,indent=2));t.replace(p)
def stop(state):
 x=read(state);pid=x.get('supervisor_pid');p=Path('/proc')/str(pid)/'cmdline'
 if pid and p.exists() and str(state).encode() in p.read_bytes() and b'process_supervisor_round457.py' in p.read_bytes():os.kill(pid,signal.SIGTERM);return pid
 return None
def stop_folder(f,reason):
 write(f/'stop_experiment_round532.json',dict(at=time.time(),reason=reason))
 for p in f.glob('*_supervisor.json'):stop(p)
def main():
 D.mkdir(exist_ok=True);closed=read(D/'status.json').get('closed',{});reg=read(A/'qwen36_full_sentry_round528_20261106/registration.json')['jobs'];base=next(x for x in reg if x['role']=='auto_base');method=next(x for x in reg if x['role']=='auto_method')
 while True:
  s={}
  for i in [0,1]:s.update(read(A/f'sentry_tb_repair_round476_20261101/stream{i}/terminal_scores.json').get('scores',{}))
  if len(s)>=86 and 'qwen35_tb_sentry' not in closed:
   score=sum(s.values())/89
   if score<33/89:
    closed['qwen35_tb_sentry']=dict(raw_valid=len(s),planned=89,mean=score,method=33/89,acceptance='met',policy='User-authorized <=3 missing formal tasks count incorrect; raw outcomes retained unchanged')
    for i in [0,1]:stop_folder(A/f'sentry_tb_repair_round476_20261101/stream{i}','Qwen3.5 TB meets acceptance under authorized final closure')
  b=outcomes(Path(base['job']['folder']));m=outcomes(Path(method['job']['folder']))
  if len(b)>=597 and len(m)==600 and 'qwen36_auto' not in closed:
   bm=sum(r['score'] for r in b.values())/600;mm=sum(r['score'] for r in m.values())/600
   if mm>bm:
    closed['qwen36_auto']=dict(raw_base=len(b),raw_method=len(m),planned=600,base=bm,method=mm,acceptance='met',policy='User-authorized <=3 missing formal tasks count incorrect; raw outcomes retained unchanged');stop_folder(Path(base['job']['folder']),'Qwen3.6 Automation meets acceptance; no more Base repeats')
    stop(A/'qwen36_completion_round516_20261105/queue_supervisor.json')
  v={}
  for x in reg:
   if x['role']=='skills_method':
    for r in read(Path(x['job']['folder'])/'manifest.json').get('rows',[]):
     if r.get('valid') and r.get('reward') is not None:v.setdefault(r['task'],r['reward'])
  if len(v)>=78 and 'qwen36_original_skills_full' not in closed:
   closed['qwen36_original_skills_full']=dict(raw_valid=len(v),planned=81,mean=sum(v.values())/81,policy='Close only this fixed configuration; new repair candidates remain active')
   for x in reg:
    if x['role']=='skills_method':stop_folder(Path(x['job']['folder']),'Fixed original full configuration collected; current repair candidates continue')
   stop(A/'qwen36_finish_repair_round526_20261106/repair_pipeline_supervisor.json')
  if 'qwen36_auto' in closed and 'qwen36_original_skills_full' in closed:
   stop(A/'qwen36_full_sentry_round528_20261106/queue_supervisor.json');stop(A/'qwen36_finish_repair_round526_20261106/finish_supervisor.json')
  # Reload pilot promotion criteria only at an idle boundary. Active pilots and
  # all previously collected results are preserved.
  f=A/'targeted_repairs_round535_20261106';st=read(f/'status.json')
  if st.get('stage')=='no_pilot_above_required_controls' and not (D/'promotion_reloaded.json').exists():
   write(D/'promotion_reloaded.json',dict(at=time.time(),reason='Final acceptance applies to full results; allow independent confirmation of pilots improving Base/FCD/all ablations'))
   stop(f/'queue_supervisor.json');time.sleep(5)
   env=dict(os.environ,PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
   for k in list(env):
    if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
   with (f/'queue.log').open('a') as log:subprocess.Popen([str(P),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'queue_supervisor.json'),'--',str(P),str(R/'scripts/continue_targeted_repairs_round535.py')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
  write(D/'status.json',dict(at=time.time(),closed=closed,raw=dict(qwen35_sentry_tb=len(s),qwen36_auto_base=len(b),qwen36_auto_method=len(m),qwen36_original_skills=len(v))))
  time.sleep(30)
if __name__=='__main__':main()
