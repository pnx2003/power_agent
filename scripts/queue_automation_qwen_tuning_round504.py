"""Pilot, independently confirm, then complete one frozen Qwen3.5 sampling recipe."""
import fcntl,json,os,signal,subprocess,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/automation_qwen_tuning_round504_20261103';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def compare(v,c,tasks):
 names=set(v)&set(c)&set(tasks)
 return dict(n=len(names),complete=len(names)==len(tasks),candidate_mean=sum(v[t]['score'] for t in names)/len(names) if names else None,control_mean=sum(c[t]['score'] for t in names)/len(names) if names else None,delta=sum(v[t]['score']-c[t]['score'] for t in names)/len(names) if names else None)
def main():
 reg=read(D/'registration.json');children={};admitted=set();winner=None;env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RESEARCH_BACKGROUND_JOB='1')
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  def launch(j):
   f=Path(j['folder'])
   if j['id'] in admitted:return
   with (f/'queue504.log').open('a') as log:
    p=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'supervisor504.json'),'--',str(PY),str(R/'scripts/run_automation_qwen_round504.py'),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
   children[j['id']]=p;admitted.add(j['id'])
  pilots=[j for j in reg['jobs'] if j['phase']=='pilot']
  for j in pilots:launch(j)
  while time.time()<reg['deadline_epoch']:
   values={j['id']:outcomes(Path(j['folder'])) for j in reg['jobs']}
   F=R/'artifacts/experiment_completion_round480_20261101/jobs';controls={'Base':{},'FCD':{},'Sentry':outcomes(F/'qwen35_automationbench_sentry_author_s111')}
   for line in (R/'paper/feedback_conditioned_sampling/data/task_results.jsonl').open():
    x=json.loads(line)
    if x['model']=='qwen35' and x['benchmark']=='AutomationBench' and x['method'] in ['Base','FCD'] and x.get('observed',True):controls[x['method']][x['task']]={'score':float(x['score'])}
   rows=[dict(id=j['id'],variant=j['variant'],phase=j['phase'],n=len(values[j['id']]),planned=j['planned'],comparisons={k:compare(values[j['id']],c,reg['phases'][j['phase']]) for k,c in controls.items()},process_exit=children[j['id']].poll() if j['id'] in children else None) for j in reg['jobs']]
   checks={x['id']:x['comparisons'] for x in rows};stage='pilot_running'
   complete=lambda j:len(values[j['id']])==j['planned']
   qualified=lambda j:all(c['complete'] and c['delta']>0 for c in checks[j['id']].values())
   if all(complete(j) for j in pilots):
    stage='await_matched_controls'
    if all(all(c['complete'] for c in checks[j['id']].values()) for j in pilots):
     candidates=[j for j in pilots if qualified(j)]
     if not candidates:stage='no_pilot_improvement'
     else:
      if winner is None:winner=max(candidates,key=lambda j:sum(x['score'] for x in values[j['id']].values())/j['planned'])['variant']
      conf=next(j for j in reg['jobs'] if j['variant']==winner and j['phase']=='confirmation');stage='confirmation_running';launch(conf)
      if complete(conf):
       stage='await_confirmation_controls'
       if all(c['complete'] for c in checks[conf['id']].values()):
        if qualified(conf):
         remaining=next(j for j in reg['jobs'] if j['variant']==winner and j['phase']=='remaining');launch(remaining);stage='qualified_remaining_running' if not complete(remaining) else 'full_complete'
        else:stage='confirmation_did_not_improve'
   active={k:p.pid for k,p in children.items() if p.poll() is None}
   if not active and any(j['id'] in admitted and not complete(j) for j in reg['jobs']):stage='needs_attention'
   write(D/'status.json',dict(at=time.time(),stage=stage,winner=winner,active=active,deadline_epoch=reg['deadline_epoch'],jobs=rows,original_formal_experiments_stopped=False))
   if stage in ['full_complete','no_pilot_improvement','confirmation_did_not_improve','needs_attention']:break
   time.sleep(20)
  else:stage='window_complete'
  stopped=[]
  for k,p in children.items():
   if p.poll() is None:p.send_signal(signal.SIGTERM);stopped.append(k)
  for p in children.values():p.wait()
  write(D/'terminal.json',dict(at=time.time(),stage=stage,winner=winner,stopped_supplementary_jobs=stopped,model_services_stopped=False,original_formal_experiments_stopped=False))
if __name__=='__main__':main()
