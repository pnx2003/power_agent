"""Keep both Qwen hosts busy with fixed-grid pilots and independent confirmations."""
import fcntl,json,os,signal,subprocess,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen_dual_search_round506_20261103';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def scores(j):
 if j['benchmark']=='automation':return outcomes(Path(j['folder']))
 return {r['task']:{'score':float(r['reward'])} for r in read(Path(j['folder'])/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None}
def comparison(v,c,tasks):
 ns=set(v)&set(c)&set(tasks);n=len(ns)
 return dict(n=n,complete=n==len(tasks),candidate_mean=sum(v[t]['score'] for t in ns)/n if n else None,control_mean=sum(c[t]['score'] for t in ns)/n if n else None,delta=sum(v[t]['score']-c[t]['score'] for t in ns)/n if n else None,candidate_full=sum(v[t]['score']>=1 for t in ns),control_full=sum(c[t]['score']>=1 for t in ns))
def main():
 reg=read(D/'registration.json');children={};admitted=set();winners={};rejected={'automation':set(),'skills':set()};env=dict(os.environ,PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RESEARCH_BACKGROUND_JOB='1')
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  def launch(j):
   if j['id'] in admitted:return
   admitted.add(j['id'])
   if len(scores(j))==j['planned']:return
   f=Path(j['folder'])
   with (f/'queue506.log').open('a') as log:
    p=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'supervisor506.json'),'--',str(PY),str(R/'scripts'/j['runner']),'--job',j['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
   children[j['id']]=p
  for j in reg['sentry_jobs']:launch(j)
  controls={'automation':{},'skills':{}}
  for line in (R/'paper/feedback_conditioned_sampling/data/task_results.jsonl').open():
   x=json.loads(line)
   if x['model']=='qwen35' and x['benchmark'] in ['AutomationBench','SkillsBench']:
    bench='automation' if x['benchmark']=='AutomationBench' else 'skills'
    if x['method'] in ['Base','FCD'] or bench=='skills' and x['method'] in ['w/o error trigger','w/o loop trigger','w/o adaptive strength','temperature only','presence only']:
     controls[bench].setdefault(x['method'],{})[x['task']]={'score':float(x['score'])}
  controls['automation']['Sentry']=outcomes(R/'artifacts/experiment_completion_round480_20261101/jobs/qwen35_automationbench_sentry_author_s111')
  while time.time()<reg['deadline_epoch']:
   vals={j['id']:scores(j) for j in reg['jobs']};rows=[];checks={};stages={}
   for j in reg['jobs']:
    pairs={k:comparison(vals[j['id']],c,reg[j['benchmark']+'_phases'][j['phase']]) for k,c in controls[j['benchmark']].items()};checks[j['id']]=pairs
    rows.append(dict(id=j['id'],benchmark=j['benchmark'],variant=j['variant'],phase=j['phase'],n=len(vals[j['id']]),planned=j['planned'],comparisons=pairs,process_exit=children[j['id']].poll() if j['id'] in children else None))
   def complete(j):return len(vals[j['id']])==j['planned']
   def qualifies(j):return all(c['complete'] and c['delta']>0 and c['candidate_full']>=c['control_full'] for c in checks[j['id']].values())
   for bench in ['automation','skills']:
    jobs=[j for j in reg['jobs'] if j['benchmark']==bench];pilots=[j for j in jobs if j['phase']=='pilot'];live=lambda:sum(j['id'] in children and children[j['id']].poll() is None for j in jobs)
    good=[j for j in pilots if complete(j) and qualifies(j) and j['variant'] not in rejected[bench]]
    if bench not in winners and good:winners[bench]=max(good,key=lambda j:checks[j['id']]['Base']['candidate_mean'])['variant']
    stage='pilot_running'
    if bench in winners:
     conf=next(j for j in jobs if j['variant']==winners[bench] and j['phase']=='confirmation');stage='confirmation_running'
     if live()<reg['pilot_parallelism'][bench]:launch(conf)
     if complete(conf):
      if qualifies(conf):
       rem=next(j for j in jobs if j['variant']==winners[bench] and j['phase']=='remaining');stage='remaining_running'
       if live()<reg['pilot_parallelism'][bench]:launch(rem)
       if complete(rem):stage='full_complete'
      else:rejected[bench].add(winners.pop(bench));stage='confirmation_rejected'
    if stage!='full_complete':
     for j in pilots:
      if live()>=reg['pilot_parallelism'][bench]:break
      launch(j)
    if all(complete(j) or j['id'] in admitted and j['id'] in children and children[j['id']].poll() is not None for j in pilots) and bench not in winners and not good:stage='grid_exhausted'
    stages[bench]=stage
   sentry=[dict(id=j['id'],n=len(scores(j)),planned=j['planned'],exit_code=children[j['id']].poll() if j['id'] in children else None) for j in reg['sentry_jobs']]
   active={k:p.pid for k,p in children.items() if p.poll() is None};write(D/'status.json',dict(at=time.time(),stages=stages,winners=winners,rejected={k:sorted(v) for k,v in rejected.items()},active=active,jobs=rows,sentry=sentry,deadline_epoch=reg['deadline_epoch'],glm_jobs_stopped=False))
   if not active and all(s in ['full_complete','grid_exhausted'] for s in stages.values()):break
   time.sleep(20)
  stopped=[]
  for k,p in children.items():
   if p.poll() is None:p.send_signal(signal.SIGTERM);stopped.append(k)
  for p in children.values():p.wait()
  write(D/'terminal.json',dict(at=time.time(),stages=stages,winners=winners,stopped_supplementary_jobs=stopped,model_services_stopped=False,glm_jobs_stopped=False))
  with (D/'paper_refresh.log').open('a') as log:subprocess.run(['/usr/bin/python3',str(R/'scripts/refresh_paper_window_round501.py')],cwd=R,env=env,stdout=log,stderr=log)
if __name__=='__main__':main()
